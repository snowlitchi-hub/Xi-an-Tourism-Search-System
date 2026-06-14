# -*- coding: utf-8 -*-
"""
K-Means聚类核心模块 - 西安市旅游智能检索系统（第六阶段）

对搜索结果进行K-Means聚类，生成主题标签，实现"二次导航"。

功能：
1. 关键词搜索匹配，召回相关文档
2. 基于TF-IDF向量化
3. 自动确定K值
4. K-Means聚类
5. 聚类主题标签生成（基于融合关键词加权）
6. 聚类质量评估（Silhouette/CH/DB）
"""

import json
import logging
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Any, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

logger = logging.getLogger(__name__)


class ClusterEngine:
    """K-Means聚类引擎。

    管理从搜索召回、向量化、聚类到标签生成和评估的完整流程。

    Attributes:
        final_keywords: 融合关键词数据
        viterbi_tokens: Viterbi分词结果
        cleaned_docs: 清洗后的原始文档
        tfidf_vectorizer: TF-IDF向量化器
    """

    def __init__(self, final_keywords_path: str, viterbi_path: str,
                 cleaned_docs_path: Optional[str] = None):
        """初始化聚类引擎。

        Args:
            final_keywords_path: final_keywords.json路径
            viterbi_path: viterbi_result_v2.json路径
            cleaned_docs_path: cleaned_documents.json路径（可选，用于摘要）
        """
        self.final_keywords = self._load_json(final_keywords_path)
        self.viterbi_tokens = self._load_json(viterbi_path)
        self.cleaned_docs = None
        if cleaned_docs_path and os.path.exists(cleaned_docs_path):
            self.cleaned_docs = self._load_json(cleaned_docs_path)

        # 构建doc_id到tokens的快速查找
        self._doc_tokens_map: Dict[int, List[str]] = {}
        for entry in self.viterbi_tokens:
            doc_id = entry.get("doc_id")
            if doc_id is not None:
                self._doc_tokens_map[doc_id] = entry.get("tokens", [])

        # 构建doc_id到keyword列表的快速查找
        self._doc_keywords_map: Dict[int, List[Dict]] = {}
        for entry in self.final_keywords:
            doc_id = entry.get("doc_id")
            if doc_id is not None:
                self._doc_keywords_map[doc_id] = entry.get("keywords", [])

        # 构建doc_id到文档内容的快速查找
        self._doc_content_map: Dict[int, Dict] = {}
        if self.cleaned_docs:
            for doc in self.cleaned_docs:
                doc_id = doc.get("doc_id")
                if doc_id is not None:
                    self._doc_content_map[doc_id] = doc

        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None

    @staticmethod
    def _load_json(filepath: str) -> Any:
        """加载JSON文件。

        Args:
            filepath: 文件路径

        Returns:
            解析后的数据

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式错误
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    def search_docs(self, query: str, top_n: int = 100) -> List[int]:
        """从final_keywords中匹配查询词，召回相关文档。

        通过查询词与关键词的互相包含关系进行匹配，
        按匹配关键词的final_score之和降序排列。

        Args:
            query: 查询词
            top_n: 返回的最大文档数

        Returns:
            按匹配度降序排列的doc_id列表
        """
        query = query.strip()
        if not query:
            return []

        results: List[Tuple[int, float]] = []
        for doc_id, keywords in self._doc_keywords_map.items():
            matched_score = 0.0
            has_match = False
            for kw in keywords:
                word = kw.get("word", "")
                score = kw.get("final_score", 0.0)
                if query in word or word in query:
                    has_match = True
                    matched_score += score
            if has_match:
                results.append((doc_id, matched_score))

        # 按匹配分数降序排列
        results.sort(key=lambda x: -x[1])
        doc_ids = [r[0] for r in results[:top_n]]

        logger.info(f"搜索查询「{query}」: 匹配到 {len(results)} 篇文档，取 Top-{top_n}")
        return doc_ids

    def build_vectors(self, doc_ids: List[int]) -> Tuple[np.ndarray, List[str]]:
        """基于TF-IDF构建文档向量。

        使用sklearn的TfidfVectorizer，以viterbi分词结果为输入，
        每个文档的分词用空格拼接后向量化。

        Args:
            doc_ids: 文档ID列表

        Returns:
            元组 (向量矩阵, 特征词列表)
        """
        # 构建文档文本（空格分隔的分词结果）
        doc_texts = []
        valid_ids = []
        for doc_id in doc_ids:
            tokens = self._doc_tokens_map.get(doc_id)
            if tokens and len(tokens) > 0:
                doc_texts.append(" ".join(tokens))
                valid_ids.append(doc_id)
            else:
                logger.warning(f"文档 {doc_id} 没有分词结果，跳过")

        if len(doc_texts) < 2:
            logger.warning("有效文档不足2篇，无法构建向量")
            return np.array([]), []

        # TF-IDF向量化
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer="word",
            min_df=1,
            max_df=0.9,
            norm="l2"
        )
        X = self.tfidf_vectorizer.fit_transform(doc_texts)

        feature_names = self.tfidf_vectorizer.get_feature_names_out().tolist()
        logger.info(f"向量构建完成: {X.shape[0]}篇 × {X.shape[1]}维特征")

        return X, feature_names

    @staticmethod
    def determine_k(doc_count: int) -> int:
        """根据文档数量自动确定K值。

        Args:
            doc_count: 文档数量

        Returns:
            建议的K值
        """
        if doc_count <= 5:
            return 2
        elif doc_count <= 10:
            return 3
        elif doc_count <= 20:
            return 4
        elif doc_count <= 50:
            return 5
        else:
            return 6

    def cluster(self, doc_ids: List[int], k: Optional[int] = None
                ) -> Dict[int, int]:
        """执行K-Means聚类。

        Args:
            doc_ids: 文档ID列表
            k: 聚类数，为None时自动确定

        Returns:
            doc_id到cluster_id的映射字典

        Raises:
            ValueError: 文档数少于2或聚类失败
        """
        if len(doc_ids) < 2:
            raise ValueError(f"文档数不足（{len(doc_ids)}），至少需要2篇文档才能聚类")

        # 构建向量
        X, _ = self.build_vectors(doc_ids)
        if X.shape[0] < 2:
            raise ValueError("有效文档数不足，无法聚类")

        # 确定K值
        if k is None:
            k = self.determine_k(X.shape[0])

        # 确保K不超过样本数
        k = min(k, X.shape[0])

        if k < 2:
            raise ValueError(f"计算的K值（{k}）小于2，无法聚类")

        # K-Means聚类
        km = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
            max_iter=300
        )
        labels = km.fit_predict(X)

        # 构建doc_id到cluster_id的映射
        cluster_labels: Dict[int, int] = {}
        valid_ids = [did for did in doc_ids
                     if did in self._doc_tokens_map
                     and len(self._doc_tokens_map[did]) > 0]
        for i, doc_id in enumerate(valid_ids):
            cluster_labels[doc_id] = int(labels[i])

        logger.info(f"K-Means聚类完成: {len(valid_ids)}篇文档 → {k}个簇")
        logger.info(f"  各簇大小: {[int((labels == i).sum()) for i in range(k)]}")

        return cluster_labels

    def generate_cluster_labels(
        self, doc_ids: List[int], cluster_labels: Dict[int, int]
    ) -> Dict[str, Dict[str, Any]]:
        """生成每个聚类的主题标签。

        对每个cluster，从final_keywords中收集该cluster所有文档的关键词，
        按final_score加权统计词频，取TopN作为标签。

        Args:
            doc_ids: 文档ID列表
            cluster_labels: doc_id到cluster_id的映射

        Returns:
            cluster_profiles字典:
            {
                "cluster_0": {
                    "label": "词1 / 词2 / 词3",
                    "keywords": ["词1", "词2", "词3"],
                    "doc_count": 8
                },
                ...
            }
        """
        # 收集每个cluster的文档ID
        cluster_docs: Dict[int, List[int]] = defaultdict(list)
        for doc_id in doc_ids:
            cluster_id = cluster_labels.get(doc_id)
            if cluster_id is not None:
                cluster_docs[cluster_id].append(doc_id)

        cluster_profiles: Dict[str, Dict[str, Any]] = {}
        for cluster_id in sorted(cluster_docs.keys()):
            docs_in_cluster = cluster_docs[cluster_id]

            # 加权词频统计
            word_scores: Dict[str, float] = defaultdict(float)
            for doc_id in docs_in_cluster:
                keywords = self._doc_keywords_map.get(doc_id, [])
                for kw in keywords:
                    word = kw.get("word", "")
                    score = kw.get("final_score", 0.0)
                    if word:
                        word_scores[word] += score

            # 按加权分数降序排列
            sorted_words = sorted(word_scores.items(), key=lambda x: -x[1])

            # 取TopN作为标签
            top_keywords = [w for w, _ in sorted_words[:3]]
            label = " / ".join(top_keywords) if top_keywords else f"主题 {cluster_id + 1}"

            cluster_key = f"cluster_{cluster_id}"
            cluster_profiles[cluster_key] = {
                "label": label,
                "keywords": top_keywords,
                "doc_count": len(docs_in_cluster),
                "_cluster_id": cluster_id,
                "_doc_ids": docs_in_cluster
            }

        logger.info(f"聚类标签生成完成: {len(cluster_profiles)}个簇")
        for key, profile in cluster_profiles.items():
            logger.info(f"  {key}: {profile['label']} ({profile['doc_count']}篇)")

        return cluster_profiles

    def evaluate(self, X: np.ndarray, labels: np.ndarray
                 ) -> Optional[Dict[str, float]]:
        """聚类质量评估。

        计算三个常用聚类评估指标：
        - Silhouette Score（轮廓系数）
        - Calinski-Harabasz Score（CH指数）
        - Davies-Bouldin Score（DB指数）

        Args:
            X: 特征向量矩阵（支持稀疏矩阵）
            labels: 聚类标签数组

        Returns:
            评估指标字典，当样本太少时返回None
        """
        n_samples = X.shape[0]
        n_clusters = len(set(labels))

        if n_samples < 3 or n_clusters < 2:
            logger.warning(f"样本数（{n_samples}）或簇数（{n_clusters}）不足，跳过评估")
            return None

        # 确保每个簇至少有1个样本
        unique, counts = np.unique(labels, return_counts=True)
        if np.any(counts < 1):
            logger.warning("存在空簇，跳过评估")
            return None

        try:
            # 转换为稠密矩阵（sklearn评估指标需要稠密输入）
            if hasattr(X, 'toarray'):
                X_dense = X.toarray()
            else:
                X_dense = X

            sil = silhouette_score(X_dense, labels)
            ch = calinski_harabasz_score(X_dense, labels)
            db = davies_bouldin_score(X_dense, labels)

            scores = {
                "silhouette_score": round(float(sil), 4),
                "calinski_harabasz_score": round(float(ch), 4),
                "davies_bouldin_score": round(float(db), 4)
            }

            logger.info(f"聚类质量评估: Silhouette={scores['silhouette_score']}, "
                        f"CH={scores['calinski_harabasz_score']}, "
                        f"DB={scores['davies_bouldin_score']}")

            return scores
        except Exception as e:
            logger.warning(f"聚类评估计算失败: {e}")
            return None

    def get_doc_summary(self, doc_id: int, max_len: int = 80) -> str:
        """获取文档摘要。

        Args:
            doc_id: 文档ID
            max_len: 摘要最大字符数

        Returns:
            摘要文本
        """
        doc = self._doc_content_map.get(doc_id)
        if doc is None:
            return f"doc_{doc_id}"

        title = doc.get("title", "")
        content = doc.get("content", "")

        # 优先使用标题，否则从内容截取
        if title and len(title) <= max_len:
            return title[:max_len]
        elif content:
            return content[:max_len].replace("\n", " ")
        else:
            return f"doc_{doc_id}"
