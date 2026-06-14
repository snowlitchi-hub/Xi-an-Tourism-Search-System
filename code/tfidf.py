# -*- coding: utf-8 -*-
"""
TF-IDF关键词抽取模块 - 西安市旅游智能检索系统（第三阶段A）

提供TF、DF、IDF、TF-IDF计算及全局关键词统计功能。
支持三种TF计算方式：原始(raw)、归一化(normalized)、对数(log)。
支持Laplace平滑的IDF计算。
"""

import math
import json
import re
import logging
import os
from typing import List, Dict, Set, Tuple, Any, Optional
from collections import Counter, defaultdict
from tqdm import tqdm

logger = logging.getLogger(__name__)

# 纯数字正则（整数和浮点数）
DIGIT_PATTERN = re.compile(r'^[0-9]+(?:\.[0-9]+)?$')


def is_chinese_char(c: str) -> bool:
    """判断字符是否为CJK统一表意文字（中文字符）。

    Args:
        c: 单个字符

    Returns:
        True如果该字符是中文字符
    """
    return '\u4e00' <= c <= '\u9fff'


def is_pure_punctuation(token: str) -> bool:
    """判断token是否全为标点符号（无中文、无英文、无数字）。

    Args:
        token: 待判断的词

    Returns:
        True如果token中不包含任何中文字符、英文字母或数字
    """
    for c in token:
        if is_chinese_char(c) or c.isalpha() or c.isdigit():
            return False
    return True


class TFIDFCalculator:
    """TF-IDF关键词抽取计算器。

    提供一站式TF-IDF关键词抽取流水线：
    1. 加载分词结果
    2. 过滤停用词/单字词/数字/标点
    3. 计算TF（支持3种方式）
    4. 计算DF
    5. 计算IDF（Laplace平滑）
    6. 计算每篇文档的TF-IDF关键词
    7. 计算全局关键词排行
    8. 导出JSON

    Attributes:
        stopwords: 停用词集合
        domain_words: 领域词集合（仅用于参考，不直接参与过滤）
    """

    def __init__(self, stopwords_file: str = None, stopwords_set: Set[str] = None,
                 domain_words_file: str = None):
        """初始化TF-IDF计算器。

        Args:
            stopwords_file: 停用词文件路径（与stopwords_set二选一）
            stopwords_set: 停用词集合（与stopwords_file二选一）
            domain_words_file: 领域词文件路径（可选，仅用于参考）
        """
        if stopwords_set is not None:
            self.stopwords = stopwords_set
        elif stopwords_file is not None:
            self.stopwords = self._load_stopwords(stopwords_file)
        else:
            self.stopwords = set()

        self.domain_words = set()
        if domain_words_file:
            self.domain_words = self._load_domain_words(domain_words_file)

        logger.info(f"TFIDFCalculator初始化完成, 停用词{len(self.stopwords)}个, "
                    f"领域词{len(self.domain_words)}个")

    def _load_stopwords(self, filepath: str) -> Set[str]:
        """加载停用词表。

        Args:
            filepath: 停用词文件路径（一行一个词）

        Returns:
            停用词集合
        """
        stopwords = set()
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        stopwords.add(word)
            logger.info(f"加载停用词表: {filepath}, 共{len(stopwords)}个词")
        except FileNotFoundError:
            logger.warning(f"停用词文件不存在: {filepath}, 使用空停用词表")
        except Exception as e:
            logger.error(f"加载停用词表失败: {e}, 使用空停用词表")
        return stopwords

    def _load_domain_words(self, filepath: str) -> Set[str]:
        """加载领域词表。

        Args:
            filepath: 领域词文件路径（一行一个词）

        Returns:
            领域词集合
        """
        words = set()
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        words.add(word)
            logger.info(f"加载领域词表: {filepath}, 共{len(words)}个词")
        except FileNotFoundError:
            logger.warning(f"领域词文件不存在: {filepath}")
        except Exception as e:
            logger.error(f"加载领域词表失败: {e}")
        return words

    def load_tokenized_documents(self, filepath: str) -> List[Dict]:
        """加载分词后的文档数据。

        Args:
            filepath: viterbi_result_v2.json路径

        Returns:
            文档列表，每项为 {"doc_id": int, "tokens": [str, ...]}

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式损坏
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"分词结果文件不存在: {filepath}")

        logger.info(f"加载分词结果: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            documents = json.load(f)

        if not isinstance(documents, list):
            raise ValueError("分词结果格式错误：应为JSON数组")

        logger.info(f"加载完成: {len(documents)}篇文档")
        return documents

    def filter_tokens(self, tokens: List[str]) -> List[str]:
        """过滤token序列。

        过滤策略：
        - 空字符串
        - 停用词表中的词
        - 单字词（长度 < 2）
        - 纯数字（整数和浮点数）
        - 纯标点符号

        Args:
            tokens: 原始token列表

        Returns:
            过滤后的token列表
        """
        filtered = []
        for token in tokens:
            # 空字符串过滤
            if not token or not token.strip():
                continue
            token = token.strip()

            # 停用词过滤
            if token in self.stopwords:
                continue

            # 单字词过滤（长度 < 2）
            if len(token) < 2:
                continue

            # 纯数字过滤
            if DIGIT_PATTERN.match(token):
                continue

            # 纯标点过滤
            if is_pure_punctuation(token):
                continue

            filtered.append(token)

        return filtered

    def compute_tf(self, documents: List[Dict]) -> Dict[str, float]:
        """计算全局词频（TF），对所有文档中的词进行汇总。

        三种计算方式由config中的TF_METHOD决定：
        - raw: tf = count(t, d)，对所有文档累加
        - normalized: tf = count(t, d) / len(doc_tokens)，累加
        - log: tf = log(count(t, d)) + 1，累加（count=0时tf=0）

        返回的是全局汇总TF（所有文档的TF值累加），
        而非单篇文档的TF。

        Args:
            documents: 文档列表，每项含doc_id和tokens字段

        Returns:
            词到全局TF值的映射字典
        """
        from config import TF_METHOD

        logger.info(f"计算全局TF, 方法={TF_METHOD}...")
        tf_counter = Counter()

        for doc in tqdm(documents, desc="计算TF"):
            filtered_tokens = self.filter_tokens(doc.get('tokens', []))
            if not filtered_tokens:
                continue

            doc_tf = Counter(filtered_tokens)

            if TF_METHOD == 'raw':
                tf_counter.update(doc_tf)
            elif TF_METHOD == 'normalized':
                doc_len = len(filtered_tokens)
                for word, count in doc_tf.items():
                    tf_counter[word] += count / doc_len
            elif TF_METHOD == 'log':
                for word, count in doc_tf.items():
                    tf_counter[word] += math.log(count) + 1

        result = {word: round(tf, 6) for word, tf in tf_counter.items()}
        logger.info(f"TF计算完成: {len(result)}个词")
        return result

    def compute_df(self, documents: List[Dict]) -> Dict[str, int]:
        """计算文档频率（DF）。

        统计每个词出现在多少篇文档中（每篇文档只计一次）。

        Args:
            documents: 文档列表，每项含doc_id和tokens字段

        Returns:
            词到文档频率的映射字典
        """
        logger.info("计算文档频率DF...")
        df_counter = Counter()

        for doc in tqdm(documents, desc="计算DF"):
            filtered_tokens = self.filter_tokens(doc.get('tokens', []))
            if not filtered_tokens:
                continue
            # 每篇文档中的词只计一次
            unique_tokens = set(filtered_tokens)
            df_counter.update(unique_tokens)

        result = dict(df_counter.most_common())
        logger.info(f"DF计算完成: {len(result)}个词")
        return result

    def compute_idf(self, df_stats: Dict[str, int], total_docs: int) -> Dict[str, float]:
        """计算逆文档频率（IDF）。

        公式：idf(t) = log((N + 1) / (df + 1)) + 1
        使用Laplace平滑（+1平滑），避免df=0导致除零错误。

        Args:
            df_stats: 文档频率字典 {词: df值}
            total_docs: 总文档数N

        Returns:
            词到IDF值的映射字典
        """
        logger.info(f"计算IDF, 总文档数={total_docs}...")
        idf_dict = {}

        for word, df in tqdm(df_stats.items(), desc="计算IDF"):
            idf_value = math.log((total_docs + 1) / (df + 1)) + 1
            idf_dict[word] = round(idf_value, 6)

        logger.info(f"IDF计算完成: {len(idf_dict)}个词")
        return idf_dict

    def compute_tfidf(self, documents: List[Dict], idf_stats: Dict[str, float]
                      ) -> List[Dict]:
        """计算每篇文档的TF-IDF关键词。

        对每篇文档：
        1. 过滤token
        2. 计算词频（使用config中指定的TF方法）
        3. 对每个词计算 TF * IDF
        4. 按分数降序排列，取TopK

        Args:
            documents: 文档列表
            idf_stats: IDF字典 {词: idf值}

        Returns:
            每篇文档的TF-IDF关键词列表：
            [{"doc_id": int, "keywords": [{"word": str, "score": float}, ...]}, ...]
        """
        from config import TF_METHOD, TOP_K_KEYWORDS

        logger.info(f"计算TF-IDF关键词, TF方法={TF_METHOD}, TopK={TOP_K_KEYWORDS}...")
        tfidf_results = []

        for doc in tqdm(documents, desc="计算TF-IDF"):
            doc_id = doc.get('doc_id', 0)
            filtered_tokens = self.filter_tokens(doc.get('tokens', []))
            if not filtered_tokens:
                tfidf_results.append({"doc_id": doc_id, "keywords": []})
                continue

            # 计算文档内词频
            doc_tf_counter = Counter(filtered_tokens)
            doc_len = len(filtered_tokens)

            # 计算TF-IDF分数
            scores = {}
            for word, count in doc_tf_counter.items():
                # 跳过不在IDF字典中的词（正常情况下所有过滤后的词都在IDF中）
                idf_value = idf_stats.get(word, 0.0)
                if idf_value == 0.0:
                    continue

                # 计算TF
                if TF_METHOD == 'raw':
                    tf_value = count
                elif TF_METHOD == 'normalized':
                    tf_value = count / doc_len if doc_len > 0 else 0.0
                elif TF_METHOD == 'log':
                    tf_value = math.log(count) + 1
                else:
                    tf_value = count

                scores[word] = round(tf_value * idf_value, 6)

            # 排序取TopK
            sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_keywords = [{"word": word, "score": score}
                            for word, score in sorted_words[:TOP_K_KEYWORDS]]

            tfidf_results.append({"doc_id": doc_id, "keywords": top_keywords})

        logger.info(f"TF-IDF计算完成: {len(tfidf_results)}篇文档")
        return tfidf_results

    def compute_global_keywords(self, tfidf_results: List[Dict], top_k: int = 500
                                ) -> List[Dict]:
        """计算全局关键词排行榜。

        对所有文档中各词的平均TF-IDF分数进行统计，取TopK。

        Args:
            tfidf_results: TF-IDF结果 [{doc_id, keywords}]
            top_k: 返回的关键词数量

        Returns:
            全局关键词列表：[{"word": str, "score": float}, ...]
        """
        logger.info(f"计算全局关键词排行榜, TopK={top_k}...")

        # 累加每个词的TF-IDF分数和出现的文档数
        word_scores = defaultdict(float)
        word_doc_count = defaultdict(int)

        for entry in tqdm(tfidf_results, desc="统计全局关键词"):
            for kw in entry.get('keywords', []):
                word = kw['word']
                score = kw['score']
                word_scores[word] += score
                word_doc_count[word] += 1

        # 计算平均分
        avg_scores = {}
        for word, total_score in word_scores.items():
            avg_scores[word] = round(total_score / word_doc_count[word], 6)

        # 排序取TopK
        sorted_words = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
        result = [{"word": word, "score": score}
                  for word, score in sorted_words[:top_k]]

        logger.info(f"全局关键词排行榜生成完成: {len(result)}个词")
        return result

    def export_json(self, data: Any, filepath: str) -> None:
        """将数据导出为JSON文件。

        自动创建父目录。

        Args:
            data: 要导出的数据
            filepath: 输出文件路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        file_size = os.path.getsize(filepath)
        logger.info(f"已导出: {filepath} ({file_size} bytes)")
