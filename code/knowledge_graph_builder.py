# -*- coding: utf-8 -*-
"""
知识图谱构建器 - 西安旅游知识图谱
将各类语料和分析结果整合成统一的实体-关系网络。

数据源：
- 景区官方数据 (tupu_data8.csv / cleaned_documents.json)
- 依存句法解析结果 (dependency_clean.json)
- 分类结果 (document_categories.json)
- 聚类结果 (document_clusters.json)
- TF-IDF/TextRank/融合关键词 (final_keywords.json)
- 领域词表 (西安特有词汇词表_v2.txt)
- 全局关键词 (global_final_keywords.json)
"""

import json
import logging
import os
import time
from collections import defaultdict, Counter
from typing import List, Dict, Set, Tuple, Optional

logger = logging.getLogger(__name__)


class KnowledgeGraphBuilder:
    """知识图谱构建器

    整合多源数据，构建统一的知识图谱：
    - 节点：景区、交通、住宿、美食、购物、攻略等实体
    - 边：依存关系、推荐、邻近、同类、共现、属性
    """

    def __init__(self, config_module):
        self.config = config_module

        # 原始数据
        self.cleaned_documents = {}      # {doc_id: doc}
        self.doc_categories = {}         # {doc_XX: {category, probability}}
        self.doc_clusters = {}           # {doc_XX: {cluster}}
        self.doc_keywords = {}           # {doc_id: [{word, final_score}, ...]}
        self.global_keywords = []        # [{word, score}, ...]
        self.domain_words = set()        # 领域词表
        self.dependency_triples = []     # 依存解析三元组

        # 图谱数据
        self.entity_dict = {}            # {entity_name: {id, type, category, ...}}
        self.nodes = []                  # 图谱节点列表
        self.edges = []                  # 图谱边列表
        self.node_map = {}               # {entity_name: node_index}

        # 分类映射
        self.CATEGORY_CN = {
            "attraction": "景区", "food": "美食", "hotel": "住宿",
            "transport": "交通", "shopping": "购物", "guide": "攻略"
        }

    # ==================== 数据加载 ====================

    def load_all(self):
        """加载所有数据源"""
        logger.info("=" * 60)
        logger.info("加载知识图谱数据源...")
        logger.info("=" * 60)
        t0 = time.time()

        self._load_cleaned_documents()
        self._load_domain_words()
        self._load_doc_categories()
        self._load_doc_clusters()
        self._load_doc_keywords()
        self._load_global_keywords()
        self._load_dependency_triples()

        elapsed = time.time() - t0
        logger.info(f"数据加载完成，耗时 {elapsed:.2f} 秒")

    def _load_cleaned_documents(self):
        path = self.config.CLEANED_DOCUMENTS
        try:
            with open(path, 'r', encoding='utf-8') as f:
                docs_list = json.load(f)
            self.cleaned_documents = {str(d['doc_id']): d for d in docs_list}
            logger.info(f"清洗文档: {len(self.cleaned_documents)} 篇")
        except Exception as e:
            logger.warning(f"加载清洗文档失败: {e}")

    def _load_domain_words(self):
        for path in [self.config.DOMAIN_WORDS_FILE_V2, self.config.DOMAIN_WORDS_FILE]:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        w = line.strip()
                        if w:
                            self.domain_words.add(w)
                logger.info(f"领域词表: {len(self.domain_words)} 词 ({path})")
                break
            except FileNotFoundError:
                continue

    def _load_doc_categories(self):
        try:
            with open(self.config.DOCUMENT_CATEGORIES, 'r', encoding='utf-8') as f:
                self.doc_categories = json.load(f)
            logger.info(f"文档分类: {len(self.doc_categories)} 篇")
        except Exception as e:
            logger.warning(f"加载分类失败: {e}")

    def _load_doc_clusters(self):
        try:
            with open(self.config.DOCUMENT_CLUSTERS, 'r', encoding='utf-8') as f:
                self.doc_clusters = json.load(f)
            logger.info(f"文档聚类: {len(self.doc_clusters)} 篇")
        except Exception as e:
            logger.warning(f"加载聚类失败: {e}")

    def _load_doc_keywords(self):
        try:
            with open(self.config.FINAL_KEYWORDS, 'r', encoding='utf-8') as f:
                kw_list = json.load(f)
            self.doc_keywords = {str(k['doc_id']): k['keywords'] for k in kw_list}
            logger.info(f"文档关键词: {len(self.doc_keywords)} 篇")
        except Exception as e:
            logger.warning(f"加载关键词失败: {e}")

    def _load_global_keywords(self):
        try:
            with open(self.config.GLOBAL_FINAL_KEYWORDS, 'r', encoding='utf-8') as f:
                self.global_keywords = json.load(f)
            logger.info(f"全局关键词: {len(self.global_keywords)} 个")
        except Exception as e:
            logger.warning(f"加载全局关键词失败: {e}")

    def _load_dependency_triples(self):
        try:
            with open(self.config.KG_DEPENDENCY_CLEAN, 'r', encoding='utf-8') as f:
                self.dependency_triples = json.load(f)
            logger.info(f"依存三元组: {len(self.dependency_triples)} 条")
        except FileNotFoundError:
            logger.warning("依存解析结果不存在，将跳过")
            self.dependency_triples = []

    # ==================== 实体字典构建 ====================

    def build_entity_dictionary(self) -> Dict:
        """构建实体字典

        从多个数据源收集实体信息：
        - 领域词表
        - 景区文档标题
        - 关键词
        - 分类结果

        Returns:
            entity_dict: {entity_name: {id, type, category, source_docs, keywords}}
        """
        logger.info("构建实体字典...")
        entity_dict = {}

        # 1. 从领域词表添加所有词作为候选实体
        for word in self.domain_words:
            entity_dict[word] = {
                'name': word,
                'type': 'unknown',
                'category': 'unknown',
                'source_docs': [],
                'keywords': [],
                'doc_count': 0,
                'keyword_score': 0.0
            }

        # 2. 从景区文档添加/丰富实体
        for doc_id, doc in self.cleaned_documents.items():
            source = doc.get('source', 'qa')
            title = doc.get('title', '')

            if source == 'attraction' and title:
                # 使用标题作为实体名
                if title not in entity_dict:
                    entity_dict[title] = {
                        'name': title,
                        'type': 'attraction',
                        'category': '景区',
                        'source_docs': [],
                        'keywords': [],
                        'doc_count': 0,
                        'keyword_score': 0.0
                    }
                entity_dict[title]['type'] = 'attraction'
                entity_dict[title]['category'] = '景区'
                if int(doc_id) not in entity_dict[title]['source_docs']:
                    entity_dict[title]['source_docs'].append(int(doc_id))

                # 从标题中提取短名称匹配领域词
                for dw in self.domain_words:
                    if dw in title and dw != title:
                        if dw not in entity_dict:
                            entity_dict[dw] = {
                                'name': dw, 'type': 'attraction',
                                'category': '景区', 'source_docs': [],
                                'keywords': [], 'doc_count': 0, 'keyword_score': 0.0
                            }
                        if int(doc_id) not in entity_dict[dw]['source_docs']:
                            entity_dict[dw]['source_docs'].append(int(doc_id))

        # 3. 从关键词丰富实体信息
        for doc_id_str, keywords in self.doc_keywords.items():
            for kw in keywords:
                word = kw.get('word', '')
                score = kw.get('final_score', 0)
                if word in entity_dict and score > 0:
                    entity_dict[word]['keyword_score'] = max(
                        entity_dict[word]['keyword_score'], score)
                    if word not in entity_dict[word]['keywords']:
                        entity_dict[word]['keywords'].append(word)
                    doc_id_int = int(doc_id_str)
                    if doc_id_int not in entity_dict[word]['source_docs']:
                        entity_dict[word]['source_docs'].append(doc_id_int)

        # 4. 从分类结果标注实体类型
        for doc_key, cat_info in self.doc_categories.items():
            doc_id_str = doc_key.replace('doc_', '')
            category = cat_info.get('category', 'unknown')
            cn_name = self.CATEGORY_CN.get(category, category)

            doc = self.cleaned_documents.get(doc_id_str, {})
            title = doc.get('title', '')
            if title and title in entity_dict:
                if entity_dict[title]['type'] == 'unknown':
                    entity_dict[title]['type'] = category
                    entity_dict[title]['category'] = cn_name

        # 5. 计算每个实体的文档计数
        for name, info in entity_dict.items():
            info['doc_count'] = len(info['source_docs'])

        # 6. 过滤：移除没有文档支持的未知类型实体（保留领域词）
        filtered = {}
        for name, info in entity_dict.items():
            if info['doc_count'] > 0 or info['type'] != 'unknown' or name in self.domain_words:
                filtered[name] = info

        self.entity_dict = filtered
        logger.info(f"实体字典: {len(filtered)} 个实体")

        # 输出各类型统计
        type_count = Counter()
        for info in filtered.values():
            type_count[info['type']] += 1
        for t, c in type_count.most_common():
            logger.info(f"  类型 {t}: {c} 个")

        return filtered

    def save_entity_dictionary(self, output_path: str):
        """保存实体字典"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        output = []
        for name, info in self.entity_dict.items():
            output.append({
                'id': name,
                'name': name,
                'type': info['type'],
                'category': info['category'],
                'source_docs': info['source_docs'][:50],  # 限制长度
                'keywords': info['keywords'][:20],
                'doc_count': info['doc_count'],
                'keyword_score': round(info['keyword_score'], 4)
            })
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        logger.info(f"保存实体字典: {output_path} ({len(output)} 个)")

    # ==================== 图谱构建 ====================

    def build_graph(self) -> Tuple[List[Dict], List[Dict]]:
        """构建知识图谱节点和边

        Returns:
            (nodes, edges)
        """
        logger.info("=" * 60)
        logger.info("开始构建知识图谱...")
        logger.info("=" * 60)
        t0 = time.time()

        self.nodes = []
        self.edges = []
        self.node_map = {}

        # 1. 构建节点
        self._build_nodes()

        # 2. 构建边：依存关系
        self._build_dependency_edges()

        # 3. 构建边：文档共现关系
        self._build_cooccurrence_edges()

        # 4. 构建边：同类关系（相同分类）
        self._build_same_category_edges()

        # 5. 构建边：聚类关系
        self._build_cluster_edges()

        # 6. 构建边：关键词关联
        self._build_keyword_edges()

        # 7. 构建边：景区间邻近关系
        self._build_proximity_edges()

        elapsed = time.time() - t0
        logger.info(f"图谱构建完成: {len(self.nodes)} 节点, {len(self.edges)} 边, 耗时 {elapsed:.2f} 秒")
        return self.nodes, self.edges

    def _build_nodes(self):
        """构建图谱节点（保留所有领域词和重要实体）"""
        for name, info in self.entity_dict.items():
            # 跳过完全无数据的未知实体
            if info['doc_count'] == 0 and info['type'] == 'unknown':
                # 但在领域词表中且在三元组中出现过的，保留
                if name not in self.domain_words:
                    continue

            node = {
                'id': name,
                'name': name,
                'type': info['type'],
                'category': info['category'],
                'doc_count': info['doc_count'],
                'keyword_score': info['keyword_score'],
                'symbolSize': self._calc_node_size(info['doc_count'], info['keyword_score'])
            }
            self.nodes.append(node)
            self.node_map[name] = len(self.nodes) - 1

    def _calc_node_size(self, doc_count: int, keyword_score: float) -> int:
        """计算节点显示大小"""
        base = 20
        if doc_count > 100:
            return base + 30
        elif doc_count > 50:
            return base + 20
        elif doc_count > 10:
            return base + 10
        elif doc_count > 0:
            return base + 5
        return base + int(keyword_score * 10)

    def _build_dependency_edges(self):
        """从依存解析结果构建边"""
        if not self.dependency_triples:
            return

        # 统计 (source, target, relation) 的支持文档数和权重
        edge_stats = defaultdict(lambda: {'support_docs': set(), 'count': 0})

        for t in self.dependency_triples:
            subj = t.get('subject', '')
            obj = t.get('object', '')
            rel = t.get('predicate', '相关')
            doc_id = t.get('source_doc')

            # 两个端点都必须在实体字典中
            if subj in self.node_map and obj in self.node_map:
                key = (subj, obj, rel)
                edge_stats[key]['count'] += 1
                if doc_id:
                    edge_stats[key]['support_docs'].add(doc_id)

        # 生成边
        for (subj, obj, rel), stats in edge_stats.items():
            if stats['count'] >= self.config.KG_MIN_SUPPORT_DOCS:
                weight = min(1.0, stats['count'] / 20.0)
                self.edges.append({
                    'source': subj,
                    'target': obj,
                    'relation': rel,
                    'weight': round(weight, 4),
                    'support_docs': sorted(list(stats['support_docs']))[:50],
                    'count': stats['count'],
                    'source_type': 'dependency'
                })

        logger.info(f"  依存关系边: {len(self.edges)} 条")

    def _build_cooccurrence_edges(self):
        """基于文档共现构建边"""
        # 统计实体对在同一文档中的共现次数
        cooccur = defaultdict(int)
        entity_docs = defaultdict(set)  # entity -> docs

        for name, info in self.entity_dict.items():
            for d in info['source_docs']:
                entity_docs[name].add(d)

        # 只计算主要实体的共现（减少计算量）
        main_entities = [name for name, info in self.entity_dict.items()
                         if info['doc_count'] >= self.config.KG_MIN_CO_OCCUR_FREQ]

        for i in range(len(main_entities)):
            e1 = main_entities[i]
            docs1 = entity_docs.get(e1, set())
            for j in range(i + 1, len(main_entities)):
                e2 = main_entities[j]
                docs2 = entity_docs.get(e2, set())
                common = docs1 & docs2
                if len(common) >= self.config.KG_MIN_CO_OCCUR_FREQ:
                    cooccur[(e1, e2)] = len(common)

        # 生成边（避免与已有边重复）
        existing_pairs = set()
        for e in self.edges:
            pair = (e['source'], e['target'])
            existing_pairs.add(pair)
            existing_pairs.add((e['target'], e['source']))

        count = 0
        for (e1, e2), freq in cooccur.items():
            if (e1, e2) in existing_pairs:
                continue
            weight = min(1.0, freq / 50.0)
            self.edges.append({
                'source': e1,
                'target': e2,
                'relation': '共现',
                'weight': round(weight, 4),
                'support_docs': [],
                'count': freq,
                'source_type': 'cooccurrence'
            })
            count += 1

        logger.info(f"  共现关系边: {count} 条")

    def _build_same_category_edges(self):
        """基于相同分类构建边"""
        # 按分类分组实体
        category_entities = defaultdict(list)
        for name, info in self.entity_dict.items():
            if info['type'] != 'unknown' and info['doc_count'] > 0:
                category_entities[info['type']].append(name)

        existing_pairs = set()
        for e in self.edges:
            pair = (e['source'], e['target'])
            existing_pairs.add(pair)
            existing_pairs.add((e['target'], e['source']))

        count = 0
        for cat, entities in category_entities.items():
            if len(entities) < 2:
                continue
            # 每个分类只取Top 20实体建边（避免过多）
            top_entities = sorted(entities,
                                  key=lambda x: self.entity_dict[x]['doc_count'],
                                  reverse=True)[:20]
            for i in range(len(top_entities)):
                for j in range(i + 1, len(top_entities)):
                    e1, e2 = top_entities[i], top_entities[j]
                    if (e1, e2) in existing_pairs:
                        continue
                    self.edges.append({
                        'source': e1,
                        'target': e2,
                        'relation': '同类',
                        'weight': round(0.5 + 0.5 * (i == 0 or j == 0), 4),
                        'support_docs': [],
                        'count': 1,
                        'source_type': 'category',
                        'category': cat
                    })
                    count += 1

        logger.info(f"  同类关系边: {count} 条")

    def _build_cluster_edges(self):
        """基于聚类结果构建边：同一簇的文档共享的实体关联"""
        # 统计每个簇的实体
        cluster_entities = defaultdict(lambda: defaultdict(int))
        for doc_key, cluster_info in self.doc_clusters.items():
            doc_id_str = doc_key.replace('doc_', '')
            cluster_id = cluster_info.get('cluster')
            if cluster_id is None:
                continue
            doc = self.cleaned_documents.get(doc_id_str, {})
            title = doc.get('title', '')
            if title and title in self.entity_dict:
                cluster_entities[cluster_id][title] += 1

        existing_pairs = set()
        for e in self.edges:
            pair = (e['source'], e['target'])
            existing_pairs.add(pair)
            existing_pairs.add((e['target'], e['source']))

        count = 0
        for cluster_id, entities in cluster_entities.items():
            top_entities = sorted(entities.items(), key=lambda x: -x[1])[:15]
            for i in range(len(top_entities)):
                for j in range(i + 1, len(top_entities)):
                    e1, e2 = top_entities[i][0], top_entities[j][0]
                    if (e1, e2) in existing_pairs or e1 not in self.node_map or e2 not in self.node_map:
                        continue
                    self.edges.append({
                        'source': e1,
                        'target': e2,
                        'relation': f'簇{cluster_id}',
                        'weight': round(0.6, 4),
                        'support_docs': [],
                        'count': min(top_entities[i][1], top_entities[j][1]),
                        'source_type': 'cluster',
                        'cluster_id': cluster_id
                    })
                    count += 1

        logger.info(f"  聚类关系边: {count} 条")

    def _build_keyword_edges(self):
        """基于关键词关联构建边（关键词和主题实体之间的特征关系）"""
        # 使用全局关键词作为实体特征
        global_kw_set = {kw['word'] for kw in self.global_keywords[:200]}

        existing_pairs = set()
        for e in self.edges:
            existing_pairs.add((e['source'], e['target']))

        count = 0
        for doc_id_str, keywords in self.doc_keywords.items():
            doc = self.cleaned_documents.get(doc_id_str, {})
            title = doc.get('title', '')
            if not title or title not in self.node_map:
                continue

            for kw in keywords[:10]:  # Top 10 关键词
                word = kw.get('word', '')
                score = kw.get('final_score', 0)
                if (word in self.node_map and word != title
                        and (title, word) not in existing_pairs
                        and score >= self.config.KG_MIN_ENTITY_KEYWORD_SCORE):
                    self.edges.append({
                        'source': title,
                        'target': word,
                        'relation': '特征',
                        'weight': round(score, 4),
                        'support_docs': [int(doc_id_str)],
                        'count': 1,
                        'source_type': 'keyword'
                    })
                    existing_pairs.add((title, word))
                    count += 1

        logger.info(f"  关键词特征边: {count} 条")

    def _build_proximity_edges(self):
        """基于景区文档中的地区信息构建邻近关系（限制边数）"""
        area_entities = defaultdict(list)
        for doc_id, doc in self.cleaned_documents.items():
            if doc.get('source') != 'attraction':
                continue
            meta = doc.get('metadata', {})
            area = meta.get('地区', '')
            if not area or area == '西安':
                continue
            title = doc.get('title', '')
            if title in self.node_map:
                area_entities[area].append(title)

        existing_pairs = set()
        for e in self.edges:
            existing_pairs.add((e['source'], e['target']))

        MAX_EDGES_PER_AREA = 50  # 每个地区最多50条边
        count = 0
        for area, entities in area_entities.items():
            if len(entities) < 2:
                continue
            # 取前20个主要实体，避免组合爆炸
            top = sorted(entities, key=lambda x: self.entity_dict.get(x, {}).get('doc_count', 0), reverse=True)[:20]
            for i in range(len(top)):
                for j in range(i + 1, len(top)):
                    if count >= MAX_EDGES_PER_AREA:
                        break
                    e1, e2 = top[i], top[j]
                    if (e1, e2) in existing_pairs:
                        continue
                    self.edges.append({
                        'source': e1,
                        'target': e2,
                        'relation': '邻近',
                        'weight': 0.8,
                        'support_docs': [],
                        'count': 1,
                        'source_type': 'proximity',
                        'area': area
                    })
                    existing_pairs.add((e1, e2))
                    count += 1
                if count >= MAX_EDGES_PER_AREA:
                    break

        logger.info(f"  邻近关系边: {count} 条")

    # ==================== 边去重 ====================

    def deduplicate_edges(self):
        """去重边：同source-target-relation合并，保留最高权重"""
        edge_key = {}
        for e in self.edges:
            key = (e['source'], e['target'], e['relation'])
            if key not in edge_key or e['weight'] > edge_key[key]['weight']:
                edge_key[key] = e

        before = len(self.edges)
        self.edges = list(edge_key.values())
        after = len(self.edges)
        logger.info(f"边去重: {before} -> {after} (移除 {before-after} 条)")

    # ==================== 统计 ====================

    def compute_statistics(self) -> Dict:
        """计算知识图谱统计信息"""
        stats = {
            'total_nodes': len(self.nodes),
            'total_edges': len(self.edges),
            'node_types': {},
            'edge_relations': {},
            'edge_source_types': {},
            'average_degree': 0.0,
            'top_relations': []
        }

        # 节点类型统计
        type_count = Counter()
        for node in self.nodes:
            t = node.get('type', 'unknown')
            type_count[t] += 1
        stats['node_types'] = dict(type_count.most_common())

        # 边关系统计
        rel_count = Counter()
        src_type_count = Counter()
        for edge in self.edges:
            rel_count[edge.get('relation', 'unknown')] += 1
            src_type_count[edge.get('source_type', 'unknown')] += 1
        stats['edge_relations'] = dict(rel_count.most_common())
        stats['edge_source_types'] = dict(src_type_count.most_common())

        # 平均度数
        if self.nodes:
            degree_sum = sum(
                sum(1 for e in self.edges if e['source'] == node['id'] or e['target'] == node['id'])
                for node in self.nodes
            )
            stats['average_degree'] = round(degree_sum / len(self.nodes), 2)

        # Top关系
        stats['top_relations'] = [
            {'relation': rel, 'count': cnt}
            for rel, cnt in rel_count.most_common(10)
        ]

        return stats

    def save_graph(self, graph_path: str, stats_path: str):
        """保存图谱和统计"""
        os.makedirs(os.path.dirname(graph_path), exist_ok=True)

        graph = {
            'nodes': self.nodes,
            'edges': self.edges
        }
        with open(graph_path, 'w', encoding='utf-8') as f:
            json.dump(graph, f, ensure_ascii=False, indent=2)
        logger.info(f"保存知识图谱: {graph_path} ({len(self.nodes)} 节点, {len(self.edges)} 边)")

        stats = self.compute_statistics()
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        logger.info(f"保存统计信息: {stats_path}")
        for k, v in stats.items():
            logger.info(f"  {k}: {v}")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    import config
    builder = KnowledgeGraphBuilder(config)
    builder.load_all()
    builder.build_entity_dictionary()
    builder.build_graph()
    builder.deduplicate_edges()
    builder.save_graph(config.KG_GRAPH, config.KG_STATISTICS)
    print("知识图谱构建完成。")
