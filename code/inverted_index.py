# -*- coding: utf-8 -*-
"""
倒排索引构建模块 - 西安市旅游智能检索系统
第四阶段A：基础倒排索引构建

提供 InvertedIndexBuilder 类，负责：
1. 读取分词结果文档
2. 构建倒排索引（词项→文档列表）
3. 构建词项词典（词项→df + tf_total）
4. 统计文档长度
5. 保存索引文件
"""

import json
import os
import logging
from typing import List, Dict, Set, Tuple, Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)


class InvertedIndexBuilder:
    """倒排索引构建器

    从分词结果构建倒排索引，支持停用词过滤和最小文档频率过滤。

    Attributes:
        stopwords: 停用词集合
        min_df: 最小文档频率阈值
        use_stopwords: 是否过滤停用词
        use_domain_dict: 是否只保留领域词典中的词
        domain_words: 领域词汇集合
        inverted_index: 倒排索引 {term: [{doc_id, tf}, ...]}
        term_dictionary: 词项词典 {term: {df, tf_total}}
        document_lengths: 文档长度 {doc_id_str: length}
    """

    def __init__(self, config):
        """初始化倒排索引构建器

        Args:
            config: 配置模块，需包含以下属性：
                - INDEX_MIN_DF: int，最小文档频率
                - INDEX_USE_STOPWORDS: bool，是否过滤停用词
                - INDEX_USE_DOMAIN_DICT: bool，是否只保留词典中的词
                - STOPWORDS_FILE: str，停用词表路径
                - DOMAIN_WORDS_FILE_V2: str，领域词典路径
        """
        self.stopwords: Set[str] = set()
        self.min_df: int = getattr(config, 'INDEX_MIN_DF', 1)
        self.use_stopwords: bool = getattr(config, 'INDEX_USE_STOPWORDS', True)
        self.use_domain_dict: bool = getattr(config, 'INDEX_USE_DOMAIN_DICT', False)
        self.domain_words: Set[str] = set()

        # 加载停用词
        if self.use_stopwords:
            stopwords_path = getattr(config, 'STOPWORDS_FILE', None)
            if stopwords_path and os.path.exists(stopwords_path):
                self._load_stopwords(stopwords_path)
                logger.info("已加载 %d 个停用词", len(self.stopwords))
            else:
                logger.warning("停用词表不存在或路径为空，跳过停用词过滤")

        # 加载领域词典
        if self.use_domain_dict:
            domain_path = getattr(config, 'DOMAIN_WORDS_FILE_V2', None)
            if domain_path and os.path.exists(domain_path):
                self._load_domain_words(domain_path)
                logger.info("已加载 %d 个领域词", len(self.domain_words))
            else:
                logger.warning("领域词典不存在或路径为空，跳过领域词过滤")

        # 索引数据结构
        self.inverted_index: Dict[str, List[Dict]] = {}
        self.term_dictionary: Dict[str, Dict] = {}
        self.document_lengths: Dict[str, int] = {}

    def _load_stopwords(self, path: str) -> None:
        """加载停用词表

        Args:
            path: 停用词表文件路径
        """
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        self.stopwords.add(word)
        except (FileNotFoundError, IOError) as e:
            logger.error("读取停用词表失败: %s", e)
            raise

    def _load_domain_words(self, path: str) -> None:
        """加载领域词典

        Args:
            path: 领域词典文件路径
        """
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        self.domain_words.add(word)
        except (FileNotFoundError, IOError) as e:
            logger.error("读取领域词典失败: %s", e)
            raise

    def load_documents(self, path: str) -> Tuple[List[List[str]], List[int]]:
        """读取分词结果文档

        Args:
            path: tokenized_documents.json 文件路径

        Returns:
            (tokens_list, doc_ids) 元组
            - tokens_list: 每篇文档的分词结果列表
            - doc_ids: 对应的文档ID列表

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式损坏
            ValueError: 数据格式不符合预期
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"分词结果文件不存在: {path}")

        logger.info("正在读取分词结果文件: %s", path)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            logger.error("JSON解析失败: %s", e)
            raise

        if not isinstance(data, list):
            raise ValueError(
                f"tokenized_documents.json 格式错误：期望 list，实际为 {type(data).__name__}"
            )

        tokens_list: List[List[str]] = []
        doc_ids: List[int] = []

        for item in tqdm(data, desc="读取文档"):
            if not isinstance(item, dict):
                logger.warning("跳过非 dict 数据项: %s", type(item).__name__)
                continue
            doc_id = item.get("doc_id")
            tokens = item.get("tokens", [])
            if doc_id is None:
                logger.warning("跳过缺少 doc_id 的数据项")
                continue
            if not isinstance(tokens, list):
                logger.warning("跳过 tokens 非列表的数据项, doc_id=%s", doc_id)
                continue
            doc_ids.append(doc_id)
            tokens_list.append(tokens)

        logger.info("成功读取 %d 篇文档", len(doc_ids))
        return tokens_list, doc_ids

    def build_index(
        self,
        tokens_list: List[List[str]],
        doc_ids: List[int]
    ) -> None:
        """构建倒排索引和词项词典

        对每个词项，统计：
        - df (document frequency): 包含该词的文档数
        - tf_total: 所有文档中该词的总出现次数
        - 每个文档中的 tf (term frequency)

        Args:
            tokens_list: 每篇文档的分词结果列表
            doc_ids: 对应的文档ID列表
        """
        if not tokens_list or not doc_ids:
            logger.warning("输入为空，跳过索引构建")
            return

        if len(tokens_list) != len(doc_ids):
            raise ValueError(
                f"tokens_list 长度 ({len(tokens_list)}) 与 "
                f"doc_ids 长度 ({len(doc_ids)}) 不匹配"
            )

        logger.info("开始构建倒排索引...")

        # 第一轮：统计全局词频和文档频率
        # term_df_tf: {term: {df_count, tf_total}}
        term_df_tf: Dict[str, Dict[str, int]] = {}
        # doc_term_tf: {doc_id: {term: tf}}
        doc_term_tf: Dict[int, Dict[str, int]] = {}

        for i, (tokens, doc_id) in enumerate(
            tqdm(zip(tokens_list, doc_ids), desc="统计词频", total=len(doc_ids))
        ):
            if not tokens:
                doc_term_tf[doc_id] = {}
                continue

            # 统计当前文档的词频
            term_tf: Dict[str, int] = {}
            for token in tokens:
                # 停用词过滤
                if self.use_stopwords and token in self.stopwords:
                    continue
                # 领域词典过滤
                if self.use_domain_dict and token not in self.domain_words:
                    continue

                term_tf[token] = term_tf.get(token, 0) + 1

            doc_term_tf[doc_id] = term_tf

            # 更新全局统计
            for term, tf in term_tf.items():
                if term not in term_df_tf:
                    term_df_tf[term] = {"df": 0, "tf_total": 0}
                term_df_tf[term]["df"] += 1
                term_df_tf[term]["tf_total"] += tf

        # 过滤低频词
        if self.min_df > 1:
            terms_to_remove = [
                term for term, stats in term_df_tf.items()
                if stats["df"] < self.min_df
            ]
            for term in terms_to_remove:
                del term_df_tf[term]
            logger.info("低频词过滤: 移除 %d 个 df < %d 的词项",
                        len(terms_to_remove), self.min_df)

        # 第二轮：构建倒排列表
        logger.info("构建倒排列表...")
        inverted_index: Dict[str, List[Dict]] = {}
        for term in term_df_tf:
            inverted_index[term] = []

        for doc_id, term_tf in tqdm(doc_term_tf.items(), desc="构建倒排列表"):
            for term, tf in term_tf.items():
                if term in inverted_index:
                    inverted_index[term].append({"doc_id": doc_id, "tf": tf})

        # 对每个词的倒排列表按 tf 降序排列
        logger.info("对倒排列表排序...")
        for term in tqdm(inverted_index, desc="排序倒排列表"):
            inverted_index[term].sort(key=lambda x: x["tf"], reverse=True)

        # 构建 term dictionary
        term_dictionary: Dict[str, Dict] = {}
        for term, stats in term_df_tf.items():
            term_dictionary[term] = {
                "df": stats["df"],
                "tf_total": stats["tf_total"]
            }

        self.inverted_index = inverted_index
        self.term_dictionary = term_dictionary

        logger.info("索引构建完成：共 %d 个词项", len(self.term_dictionary))

    def compute_document_lengths(
        self,
        tokens_list: List[List[str]],
        doc_ids: List[int]
    ) -> Dict[str, int]:
        """统计每篇文档的词数（分词后的token数）

        Args:
            tokens_list: 每篇文档的分词结果列表
            doc_ids: 对应的文档ID列表

        Returns:
            文档长度字典 {doc_id_str: length}
        """
        lengths: Dict[str, int] = {}
        for tokens, doc_id in tqdm(
            zip(tokens_list, doc_ids),
            desc="统计文档长度",
            total=len(doc_ids)
        ):
            if self.use_stopwords:
                # 过滤停用词后的长度
                count = sum(
                    1 for t in tokens
                    if t not in self.stopwords
                )
            else:
                count = len(tokens)
            lengths[str(doc_id)] = count

        self.document_lengths = lengths
        logger.info("文档长度统计完成：共 %d 篇文档", len(lengths))
        return lengths

    def save_index(
        self,
        inverted_index_path: str,
        term_dict_path: str,
        doc_length_path: str
    ) -> None:
        """保存倒排索引、词项词典和文档长度到JSON文件

        Args:
            inverted_index_path: 倒排索引输出路径
            term_dict_path: 词项词典输出路径
            doc_length_path: 文档长度输出路径
        """
        # 确保输出目录存在
        for path in [inverted_index_path, term_dict_path, doc_length_path]:
            os.makedirs(os.path.dirname(path), exist_ok=True)

        # 保存倒排索引
        logger.info("正在保存倒排索引: %s", inverted_index_path)
        with open(inverted_index_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.inverted_index,
                f,
                ensure_ascii=False,
                indent=2
            )
        index_size = os.path.getsize(inverted_index_path)
        logger.info("倒排索引已保存: %.2f MB", index_size / (1024 * 1024))

        # 保存词项词典
        logger.info("正在保存词项词典: %s", term_dict_path)
        with open(term_dict_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.term_dictionary,
                f,
                ensure_ascii=False,
                indent=2
            )
        dict_size = os.path.getsize(term_dict_path)
        logger.info("词项词典已保存: %.2f MB", dict_size / (1024 * 1024))

        # 保存文档长度
        logger.info("正在保存文档长度: %s", doc_length_path)
        with open(doc_length_path, 'w', encoding='utf-8') as f:
            json.dump(
                self.document_lengths,
                f,
                ensure_ascii=False,
                indent=2
            )
        length_size = os.path.getsize(doc_length_path)
        logger.info("文档长度已保存: %.2f KB", length_size / 1024)

    def get_statistics(self) -> Dict:
        """获取索引统计信息

        Returns:
            包含索引统计信息的字典
        """
        if not self.term_dictionary:
            return {
                "total_documents": 0,
                "vocabulary_size": 0,
                "total_index_entries": 0,
                "total_token_count": 0,
                "average_doc_length": 0.0,
                "max_doc_length": 0,
                "min_doc_length": 0,
                "min_df_filter": self.min_df,
                "filters_applied": []
            }

        total_docs = len(self.document_lengths)
        vocab_size = len(self.term_dictionary)
        total_entries = len(self.inverted_index)

        # 总词次
        total_tokens = sum(
            stats["tf_total"] for stats in self.term_dictionary.values()
        )

        # 文档长度统计
        doc_lengths_values = list(self.document_lengths.values())
        max_len = max(doc_lengths_values) if doc_lengths_values else 0
        min_len = min(doc_lengths_values) if doc_lengths_values else 0
        avg_len = (
            sum(doc_lengths_values) / len(doc_lengths_values)
            if doc_lengths_values else 0.0
        )

        # 记录启用的过滤规则
        filters = []
        if self.use_stopwords:
            filters.append("stopwords_filter")
        if self.use_domain_dict:
            filters.append("domain_dict_filter")
        if self.min_df > 1:
            filters.append(f"min_df_{self.min_df}")

        return {
            "total_documents": total_docs,
            "vocabulary_size": vocab_size,
            "total_index_entries": total_entries,
            "total_token_count": total_tokens,
            "average_doc_length": round(avg_len, 1),
            "max_doc_length": max_len,
            "min_doc_length": min_len,
            "min_df_filter": self.min_df,
            "filters_applied": filters
        }
