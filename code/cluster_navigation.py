# -*- coding: utf-8 -*-
"""
聚类导航数据构建模块 - 西安市旅游智能检索系统（第六阶段）

将K-Means聚类结果转换为前端可用的导航数据结构。
生成5个输出文件：document_clusters.json, cluster_profiles.json,
cluster_navigation.json, cluster_statistics.json, cluster_evaluation.json。
"""

import json
import logging
import os
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)


class ClusterNavigationBuilder:
    """聚类导航数据构建器。

    将聚类结果转换为多种格式的导航数据文件，
    供CLI展示和前端渲染使用。
    """

    def __init__(self, output_dir: str):
        """初始化导航构建器。

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    @staticmethod
    def build_navigation_data(
        cluster_profiles: Dict[str, Dict[str, Any]],
        cluster_labels: Dict[int, int],
        doc_ids: List[int]
    ) -> List[Dict[str, Any]]:
        """构建聚类导航数据。

        生成前端可用的导航列表，每个簇包含标签、关键词和文档列表。

        Args:
            cluster_profiles: 聚类画像（含label, keywords, doc_count, _cluster_id, _doc_ids）
            cluster_labels: doc_id到cluster_id的映射
            doc_ids: 所有参与聚类的文档ID列表

        Returns:
            导航数据列表（按cluster_id排序）:
            [{
                "cluster_id": 0,
                "label": "标签1 / 标签2 / 标签3",
                "count": 8,
                "documents": [doc_id, ...],
                "keywords": ["标签1", "标签2", "标签3"]
            }, ...]
        """
        navigation = []
        for cluster_key in sorted(cluster_profiles.keys(), key=lambda k: int(k.split("_")[1])):
            profile = cluster_profiles[cluster_key]
            cluster_id = profile.get("_cluster_id", 0)
            doc_ids_in_cluster = profile.get("_doc_ids", [])

            entry = {
                "cluster_id": cluster_id,
                "label": profile.get("label", f"主题 {cluster_id + 1}"),
                "count": profile.get("doc_count", len(doc_ids_in_cluster)),
                "documents": sorted(doc_ids_in_cluster),
                "keywords": profile.get("keywords", [])
            }
            navigation.append(entry)

        logger.info(f"导航数据构建完成: {len(navigation)}个簇")
        return navigation

    @staticmethod
    def build_document_clusters(
        cluster_labels: Dict[int, int]
    ) -> Dict[str, Dict[str, int]]:
        """构建文档聚类映射。

        格式: {"doc_id": {"cluster": int}}

        Args:
            cluster_labels: doc_id到cluster_id的映射

        Returns:
            文档聚类映射字典
        """
        doc_clusters = {}
        for doc_id, cluster_id in cluster_labels.items():
            doc_clusters[f"doc_{doc_id}"] = {"cluster": cluster_id}

        logger.info(f"文档聚类映射构建完成: {len(doc_clusters)}篇")
        return doc_clusters

    @staticmethod
    def build_cluster_statistics(
        cluster_profiles: Dict[str, Dict[str, Any]],
        runtime: float,
        query: str = "",
        total_docs: int = 0
    ) -> Dict[str, Any]:
        """构建聚类统计信息。

        Args:
            cluster_profiles: 聚类画像
            runtime: 运行时间（秒）
            query: 查询词
            total_docs: 总文档数

        Returns:
            聚类统计字典
        """
        cluster_counts = []
        for profile in cluster_profiles.values():
            cluster_counts.append(profile.get("doc_count", 0))

        cluster_num = len(cluster_counts)
        avg_size = round(sum(cluster_counts) / cluster_num, 2) if cluster_num > 0 else 0
        largest = max(cluster_counts) if cluster_counts else 0
        smallest = min(cluster_counts) if cluster_counts else 0

        stats = {
            "query": query,
            "total_docs": total_docs,
            "cluster_num": cluster_num,
            "average_size": avg_size,
            "largest_cluster": largest,
            "smallest_cluster": smallest,
            "runtime_seconds": round(runtime, 4)
        }

        logger.info(f"聚类统计: {cluster_num}个簇, "
                    f"平均大小={avg_size}, "
                    f"最大={largest}, 最小={smallest}")
        return stats

    @staticmethod
    def build_cluster_evaluation(
        eval_scores: Optional[Dict[str, float]]
    ) -> Dict[str, Optional[float]]:
        """构建聚类评估结果。

        Args:
            eval_scores: 评估分数（silhouette, calinski_harabasz, davies_bouldin）

        Returns:
            评估结果字典
        """
        if eval_scores is None:
            evaluation = {
                "silhouette_score": None,
                "calinski_harabasz_score": None,
                "davies_bouldin_score": None,
                "note": "样本数量或簇数不足，无法评估"
            }
        else:
            evaluation = {
                "silhouette_score": eval_scores.get("silhouette_score"),
                "calinski_harabasz_score": eval_scores.get("calinski_harabasz_score"),
                "davies_bouldin_score": eval_scores.get("davies_bouldin_score")
            }

        return evaluation

    def save_json(self, data: Any, filename: str) -> str:
        """保存JSON文件到输出目录。

        Args:
            data: 要保存的数据
            filename: 文件名（相对路径）

        Returns:
            保存的完整文件路径
        """
        filepath = os.path.join(self.output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"文件已保存: {filepath}")
        return filepath
