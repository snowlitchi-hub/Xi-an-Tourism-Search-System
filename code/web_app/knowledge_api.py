# -*- coding: utf-8 -*-
"""
知识图谱API - 西安旅游智能检索系统
提供知识图谱实体查询和子图查询接口
"""

import json
import logging
import os
import sys
import time

# 将上级目录加入路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logger = logging.getLogger(__name__)


class KnowledgeGraphAPI:
    """知识图谱API封装

    加载知识图谱数据，提供：
    - 实体查询: get_entity(entity_name)
    - 子图查询: get_subgraph(entity_name, depth)
    - 图谱统计: get_statistics()
    """

    def __init__(self, config_module):
        self.config = config_module
        self.graph = {'nodes': [], 'edges': []}
        self.node_map = {}  # {node_name: node}
        self.adjacency = {}  # {node_name: [{target, relation, weight}, ...]}
        self.stats = {}
        self.load_time = 0.0

        self._load()

    def _load(self):
        """加载知识图谱数据"""
        t0 = time.time()

        # 加载图谱
        graph_path = self.config.KG_GRAPH
        try:
            with open(graph_path, 'r', encoding='utf-8') as f:
                self.graph = json.load(f)
            logger.info(f"加载知识图谱: {len(self.graph.get('nodes', []))} 节点, "
                        f"{len(self.graph.get('edges', []))} 边")
        except FileNotFoundError:
            logger.warning(f"知识图谱文件不存在: {graph_path}")
            self.graph = {'nodes': [], 'edges': []}

        # 构建节点索引
        self.node_map = {}
        for node in self.graph.get('nodes', []):
            self.node_map[node['id']] = node

        # 构建邻接表
        self.adjacency = {}
        for edge in self.graph.get('edges', []):
            src = edge['source']
            tgt = edge['target']
            rel = edge['relation']
            w = edge.get('weight', 0.5)

            # 双向添加
            if src not in self.adjacency:
                self.adjacency[src] = []
            if tgt not in self.adjacency:
                self.adjacency[tgt] = []

            self.adjacency[src].append({
                'target': tgt,
                'relation': rel,
                'weight': w,
                'target_type': self.node_map.get(tgt, {}).get('type', 'unknown')
            })
            self.adjacency[tgt].append({
                'target': src,
                'relation': rel,
                'weight': w,
                'target_type': self.node_map.get(src, {}).get('type', 'unknown')
            })

        # 加载统计
        stats_path = self.config.KG_STATISTICS
        try:
            with open(stats_path, 'r', encoding='utf-8') as f:
                self.stats = json.load(f)
        except FileNotFoundError:
            self.stats = {}

        self.load_time = time.time() - t0
        logger.info(f"知识图谱API初始化完成, 耗时 {self.load_time:.3f} 秒")

    def get_entity(self, entity_name: str) -> dict:
        """查询实体详细信息及邻居

        Args:
            entity_name: 实体名称

        Returns:
            实体信息 + 邻居列表 或 错误信息
        """
        if entity_name not in self.node_map:
            # 精确匹配失败时，尝试模糊匹配
            fuzzy = self.search_entity(entity_name, top_n=5)
            return {
                'error': f'实体 "{entity_name}" 不存在',
                'entity': entity_name,
                'suggestions': [f['id'] for f in fuzzy]
            }

        node = self.node_map[entity_name]
        neighbors = self.adjacency.get(entity_name, [])

        # 按权重降序排列，限制数量
        neighbors.sort(key=lambda x: -x['weight'])
        neighbors = neighbors[:self.config.KG_MAX_NEIGHBORS_DISPLAY]

        return {
            'entity': entity_name,
            'type': node.get('type', 'unknown'),
            'category': node.get('category', 'unknown'),
            'doc_count': node.get('doc_count', 0),
            'keyword_score': node.get('keyword_score', 0),
            'neighbors': neighbors,
            'neighbor_count': len(neighbors)
        }

    def get_subgraph(self, entity_name: str, depth: int = 1) -> dict:
        """获取指定深度的子图

        Args:
            entity_name: 中心实体名称
            depth: 扩展深度 (1或2)

        Returns:
            子图 {nodes, edges}
        """
        if entity_name not in self.node_map:
            return {'error': f'实体 "{entity_name}" 不存在', 'nodes': [], 'edges': []}

        depth = min(depth, 2)  # 限制最大深度
        visited_nodes = set()
        visited_edges = set()
        result_nodes = []
        result_edges = []

        # BFS 遍历
        queue = [(entity_name, 0)]
        visited_nodes.add(entity_name)

        while queue:
            current, d = queue.pop(0)
            node = self.node_map.get(current)
            if not node:
                continue

            result_nodes.append(node)

            if d < depth:
                neighbors = self.adjacency.get(current, [])
                for nb in neighbors:
                    target = nb['target']
                    edge_key = (current, target, nb['relation'])

                    if edge_key not in visited_edges:
                        visited_edges.add(edge_key)
                        result_edges.append({
                            'source': current,
                            'target': target,
                            'relation': nb['relation'],
                            'weight': nb['weight']
                        })

                    if target not in visited_nodes:
                        visited_nodes.add(target)
                        queue.append((target, d + 1))

        # 限制节点数
        if len(result_nodes) > self.config.KG_SUBGRAPH_MAX_NODES:
            result_nodes = result_nodes[:self.config.KG_SUBGRAPH_MAX_NODES]
            # 只保留与保留节点相关的边
            node_ids = {n['id'] for n in result_nodes}
            result_edges = [e for e in result_edges
                            if e['source'] in node_ids and e['target'] in node_ids]

        return {
            'center': entity_name,
            'nodes': result_nodes,
            'edges': result_edges,
            'node_count': len(result_nodes),
            'edge_count': len(result_edges)
        }

    def search_entity(self, query: str, top_n: int = 10) -> list:
        """搜索实体（模糊匹配）

        Args:
            query: 搜索关键词
            top_n: 最多返回数

        Returns:
            匹配的实体列表
        """
        results = []
        query_lower = query.lower()

        for node_id, node in self.node_map.items():
            if query_lower in node_id.lower():
                results.append({
                    'id': node_id,
                    'type': node.get('type', 'unknown'),
                    'category': node.get('category', 'unknown'),
                    'doc_count': node.get('doc_count', 0)
                })

        # 按文档数排序
        results.sort(key=lambda x: -x['doc_count'])
        return results[:top_n]

    def get_statistics(self) -> dict:
        """获取图谱统计信息"""
        return self.stats
