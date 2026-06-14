# -*- coding: utf-8 -*-
"""
N-Gram语言模型 - 西安市旅游检索系统

从tokenized_documents.json重建完整的Unigram/Bigram/Trigram统计，
采用Laplace Smoothing（加一平滑）计算概率。
"""

import json
import logging
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class NGramLanguageModel:
    """N-Gram语言模型。

    支持Unigram、Bigram、Trigram的概率计算，
    使用Laplace Smoothing处理未登录词。

    Attributes:
        unigram_counts: Unigram频次字典 {word: count}
        bigram_counts: Bigram频次字典 {(w1, w2): count}
        trigram_counts: Trigram频次字典 {(w1, w2, w3): count}
        vocab_size: 词表大小（V，用于加一平滑）
        total_words: 总词数
    """

    def __init__(self):
        """初始化语言模型。"""
        self.unigram_counts: Dict[str, int] = {}
        self.bigram_counts: Dict[Tuple[str, str], int] = {}
        self.trigram_counts: Dict[Tuple[str, str, str], int] = {}
        self.vocab_size: int = 0
        self.total_words: int = 0
        self._bigram_prefix_counts: Dict[str, int] = {}
        self._trigram_prefix_counts: Dict[Tuple[str, str], int] = {}

    def build_from_tokenized_documents(self, tokenized_file: str) -> None:
        """从tokenized_documents.json重建完整的N-Gram统计。

        Args:
            tokenized_file: tokenized_documents.json文件路径

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON解析错误
        """
        logger.info(f"开始从文件重建N-Gram统计: {tokenized_file}")

        unigram_counter = Counter()
        bigram_counter = Counter()
        trigram_counter = Counter()

        with open(tokenized_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("tokenized_documents.json应为数组格式")

        for doc in data:
            tokens = doc.get('tokens', [])
            if not tokens:
                continue

            # Unigram
            for token in tokens:
                if token.strip():
                    unigram_counter[token] += 1

            # Bigram
            for i in range(len(tokens) - 1):
                w1, w2 = tokens[i], tokens[i + 1]
                if w1.strip() and w2.strip():
                    bigram_counter[(w1, w2)] += 1

            # Trigram
            for i in range(len(tokens) - 2):
                w1, w2, w3 = tokens[i], tokens[i + 1], tokens[i + 2]
                if w1.strip() and w2.strip() and w3.strip():
                    trigram_counter[(w1, w2, w3)] += 1

        self.unigram_counts = dict(unigram_counter)
        self.bigram_counts = dict(bigram_counter)
        self.trigram_counts = dict(trigram_counter)
        self.total_words = sum(unigram_counter.values())
        self.vocab_size = len(unigram_counter)

        # 计算前缀计数（用于平滑概率计算）
        self._bigram_prefix_counts = defaultdict(int)
        for (w1, w2), count in self.bigram_counts.items():
            self._bigram_prefix_counts[w1] += count

        self._trigram_prefix_counts = defaultdict(int)
        for (w1, w2, w3), count in self.trigram_counts.items():
            self._trigram_prefix_counts[(w1, w2)] += count

        logger.info(
            f"N-Gram统计完成: "
            f"Unigram={len(self.unigram_counts)}, "
            f"Bigram={len(self.bigram_counts)}, "
            f"Trigram={len(self.trigram_counts)}, "
            f"词表大小={self.vocab_size}, "
            f"总词数={self.total_words}"
        )

    def unigram_prob(self, word: str) -> float:
        """计算Unigram概率 P(w)。

        Args:
            word: 目标词

        Returns:
            概率值 P(w) = count(w) / total_words
        """
        if self.total_words == 0:
            return 0.0
        count = self.unigram_counts.get(word, 0)
        return count / self.total_words

    def bigram_prob(self, w1: str, w2: str) -> float:
        """计算Bigram概率 P(w2|w1)，使用Laplace平滑。

        Args:
            w1: 前一个词
            w2: 当前词

        Returns:
            平滑后的概率 P(w2|w1) = (count(w1,w2) + 1) / (count(w1) + V)
        """
        count_bigram = self.bigram_counts.get((w1, w2), 0)
        count_w1 = self.unigram_counts.get(w1, 0)
        return (count_bigram + 1) / (count_w1 + self.vocab_size)

    def trigram_prob(self, w1: str, w2: str, w3: str) -> float:
        """计算Trigram概率 P(w3|w1,w2)，使用Laplace平滑。

        Args:
            w1: 前两个词中的第一个
            w2: 前两个词中的第二个
            w3: 当前词

        Returns:
            平滑后的概率 P(w3|w1,w2) = (count(w1,w2,w3) + 1) / (count(w1,w2) + V)
        """
        count_trigram = self.trigram_counts.get((w1, w2, w3), 0)
        count_bigram_prefix = self.bigram_counts.get((w1, w2), 0)
        return (count_trigram + 1) / (count_bigram_prefix + self.vocab_size)

    def sentence_prob(self, tokens: List[str]) -> float:
        """计算句子的概率（使用Bigram）。

        Args:
            tokens: 分词后的句子

        Returns:
            句子概率（对数概率）
        """
        if not tokens:
            return 0.0

        log_prob = 0.0
        # 第一个词用Unigram概率
        log_prob += self._log_safe(self.unigram_prob(tokens[0]))

        # 后续词用Bigram概率
        for i in range(1, len(tokens)):
            p = self.bigram_prob(tokens[i - 1], tokens[i])
            log_prob += self._log_safe(p)

        return log_prob

    def combined_prob(self, prev_word: Optional[str], word: str) -> float:
        """结合Unigram和Bigram的概率。

        如果有前一个词，使用Bigram概率；
        否则使用Unigram概率。

        Args:
            prev_word: 前一个词（可能为None）
            word: 当前词

        Returns:
            概率值
        """
        if prev_word is not None:
            return self.bigram_prob(prev_word, word)
        return self.unigram_prob(word)

    @staticmethod
    def _log_safe(prob: float) -> float:
        """安全计算对数概率。

        Args:
            prob: 概率值

        Returns:
            对数概率值
        """
        import math
        if prob <= 0:
            return float('-inf')
        return math.log(prob)

    def get_top_unigrams(self, top_k: int = 500) -> List[Tuple[str, int]]:
        """获取出现频率最高的N个Unigram。

        Args:
            top_k: 返回数量

        Returns:
            (词, 频次)列表
        """
        return sorted(self.unigram_counts.items(), key=lambda x: -x[1])[:top_k]

    def get_top_bigrams(self, top_k: int = 300) -> List[Tuple[Tuple[str, str], int]]:
        """获取出现频率最高的N个Bigram。

        Args:
            top_k: 返回数量

        Returns:
            ((w1,w2), 频次)列表
        """
        return sorted(self.bigram_counts.items(), key=lambda x: -x[1])[:top_k]

    def get_top_trigrams(self, top_k: int = 200) -> List[Tuple[Tuple[str, str, str], int]]:
        """获取出现频率最高的N个Trigram。

        Args:
            top_k: 返回数量

        Returns:
            ((w1,w2,w3), 频次)列表
        """
        return sorted(self.trigram_counts.items(), key=lambda x: -x[1])[:top_k]

    def word_exists(self, word: str) -> bool:
        """检查词是否在词表中。

        Args:
            word: 要检查的词

        Returns:
            是否在词表中
        """
        return word in self.unigram_counts

    def save_ngram_stats(self, output_file: str) -> None:
        """保存N-Gram统计到JSON文件（完整数据）。

        Args:
            output_file: 输出文件路径
        """
        data = {
            "vocab_size": self.vocab_size,
            "total_words": self.total_words,
            "unigram": {word: {"freq": count} for word, count in self.unigram_counts.items()},
            "bigram": {f"{w1} {w2}": {"freq": count}
                       for (w1, w2), count in self.bigram_counts.items()},
            "trigram": {f"{w1} {w2} {w3}": {"freq": count}
                        for (w1, w2, w3), count in self.trigram_counts.items()},
        }
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"完整N-Gram统计已保存至: {output_file}")
