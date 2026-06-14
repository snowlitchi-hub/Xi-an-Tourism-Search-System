# -*- coding: utf-8 -*-
"""
BM25排序模块 - 西安市旅游检索系统
第四阶段B：检索与排序引擎

标准BM25排序算法实现，支持IDF计算、单文档评分和候选文档排序。
"""

import math
import json
import logging
from typing import Dict, List, Tuple, Set

logger = logging.getLogger(__name__)


class BM25Ranker:
    """BM25排序器。

    实现标准BM25排序公式:
    score(q, d) = Σ IDF(qi) × tf(qi, d) × (k1 + 1) / (tf(qi, d) + k1 × (1 - b + b × dl / avgdl))
    IDF(qi) = ln((N - df(qi) + 0.5) / (df(qi) + 0.5) + 1)

    Attributes:
        k1: BM25 k1参数，控制词频饱和度
        b: BM25 b参数，控制文档长度归一化
        inverted_index: 倒排索引 {词项: [{doc_id, tf}, ...]}
        term_dictionary: 词典 {词项: {df, tf_total}}
        document_length: 文档长度 {doc_id: length}
        total_documents: 文档总数
        average_doc_length: 平均文档长度
    """

    def __init__(self, config):
        """初始化BM25排序器。

        Args:
            config: 配置模块，需包含 BM25_K1, BM25_B, INVERTED_INDEX,
                    TERM_DICTIONARY, DOCUMENT_LENGTH, INDEX_STATISTICS
        """
        self.k1 = config.BM25_K1
        self.b = config.BM25_B
        self.inverted_index: Dict[str, List[Dict]] = {}
        self.term_dictionary: Dict[str, Dict] = {}
        self.document_length: Dict[str, int] = {}
        self.total_documents: int = 0
        self.average_doc_length: float = 0.0
        self._idf_cache: Dict[str, float] = {}
        self._loaded = False

    def load_index(self) -> None:
        """加载倒排索引、词典、文档长度和统计信息。

        需要加载的文件:
            - inverted_index.json
            - term_dictionary.json
            - document_length.json
            - index_statistics.json

        Raises:
            FileNotFoundError: 任一索引文件缺失
            json.JSONDecodeError: JSON解析失败
        """
        import config

        logger.info("开始加载索引数据...")

        with open(config.INVERTED_INDEX, 'r', encoding='utf-8') as f:
            self.inverted_index = json.load(f)
        logger.info(f"倒排索引加载完成: {len(self.inverted_index)} 个词项")

        with open(config.TERM_DICTIONARY, 'r', encoding='utf-8') as f:
            self.term_dictionary = json.load(f)
        logger.info(f"词典加载完成: {len(self.term_dictionary)} 个词项")

        with open(config.DOCUMENT_LENGTH, 'r', encoding='utf-8') as f:
            self.document_length = json.load(f)
        logger.info(f"文档长度加载完成: {len(self.document_length)} 篇文档")

        with open(config.INDEX_STATISTICS, 'r', encoding='utf-8') as f:
            stats = json.load(f)
        self.total_documents = stats.get('total_documents', 0)
        self.average_doc_length = stats.get('average_doc_length', 0.0)
        logger.info(f"索引统计: {self.total_documents} 篇文档, 平均长度 {self.average_doc_length:.1f}")

        self._idf_cache = {}
        self._loaded = True

    def idf(self, word: str) -> float:
        """计算词项的IDF值。

        使用公式: IDF = ln((N - df + 0.5) / (df + 0.5) + 1)
        结果缓存以提高性能。

        Args:
            word: 词项

        Returns:
            IDF值，若df为0则返回0.0
        """
        if word in self._idf_cache:
            return self._idf_cache[word]

        term_info = self.term_dictionary.get(word)
        if term_info is None:
            self._idf_cache[word] = 0.0
            return 0.0

        df = term_info.get('df', 0)
        if df == 0 or self.total_documents == 0:
            self._idf_cache[word] = 0.0
            return 0.0

        n = self.total_documents
        idf_val = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
        self._idf_cache[word] = idf_val
        return idf_val

    def score(self, query_terms: List[str], doc_id: int) -> float:
        """计算一篇文档相对于查询的BM25得分。

        Args:
            query_terms: 查询词列表
            doc_id: 目标文档ID

        Returns:
            BM25得分
        """
        if not self._loaded:
            raise RuntimeError("索引未加载，请先调用 load_index()")

        doc_key = str(doc_id)
        doc_len = self.document_length.get(doc_key, 0)
        if doc_len == 0:
            return 0.0

        score_val = 0.0
        avgdl = self.average_doc_length if self.average_doc_length > 0 else 1.0

        for term in query_terms:
            idf_val = self.idf(term)
            if idf_val <= 0:
                continue

            # 从倒排索引中查找当前词在当前文档中的TF
            posting_list = self.inverted_index.get(term, [])
            tf = 0
            for entry in posting_list:
                if entry['doc_id'] == doc_id:
                    tf = entry['tf']
                    break

            if tf == 0:
                continue

            # BM25词频因子
            tf_norm = tf * (self.k1 + 1)
            tf_denom = tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            score_val += idf_val * tf_norm / tf_denom

        return score_val

    def rank(self, query_terms: List[str], candidates: List[int]) -> List[Tuple[int, float]]:
        """对所有候选文档计算BM25得分并排序。

        Args:
            query_terms: 查询词列表
            candidates: 候选文档ID列表

        Returns:
            按得分降序排列的 (doc_id, score) 列表
        """
        if not query_terms or not candidates:
            return []

        scored = []
        for doc_id in candidates:
            s = self.score(query_terms, doc_id)
            if s > 0:
                scored.append((doc_id, s))

        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored
