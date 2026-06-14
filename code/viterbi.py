# -*- coding: utf-8 -*-
"""
Viterbi分词器 - 西安市旅游检索系统

基于N-Gram语言模型，构建词图(DAG)并使用Viterbi动态规划
寻找最大概率路径，输出最优分词结果。
"""

import math
import logging
from typing import List, Set, Dict, Optional

from language_model import NGramLanguageModel

logger = logging.getLogger(__name__)


class ViterbiTokenizer:
    """基于Viterbi算法的分词器。

    对每个句子构建词图(DAG)，节点为每个字的位置，
    边为所有可能的词。使用Viterbi动态规划计算最大概率路径。

    Attributes:
        word_dict: 分词词典
        language_model: N-Gram语言模型
        max_word_len: 最大词长
    """

    def __init__(self, word_dict: Set[str], language_model: NGramLanguageModel):
        """初始化Viterbi分词器。

        Args:
            word_dict: 分词词典
            language_model: N-Gram语言模型
        """
        self.word_dict = word_dict
        self.lm = language_model
        self.max_word_len = max((len(w) for w in word_dict), default=5)

    def _build_dag(self, sentence: str) -> Dict[int, List[int]]:
        """构建词图(DAG)。

        对句子中的每个位置，找出所有可能的词结尾位置。

        Args:
            sentence: 句子（纯中文文本）

        Returns:
            DAG: {起始位置: [可能的结束位置列表]}
        """
        dag = {}
        n = len(sentence)

        for i in range(n):
            dag[i] = []
            # 从当前位置开始，尝试匹配所有可能的词
            for j in range(i, min(i + self.max_word_len, n)):
                word = sentence[i:j + 1]
                if word in self.word_dict:
                    dag[i].append(j)
            # 如果当前位置没有匹配到任何词，至少包含单字
            if not dag[i]:
                dag[i].append(i)

        return dag

    def _viterbi_search(self, sentence: str, dag: Dict[int, List[int]]) -> List[str]:
        """执行Viterbi动态规划搜索最优路径。

        使用对数概率避免下溢，结合Unigram和Bigram概率。

        Args:
            sentence: 句子
            dag: 词图

        Returns:
            最优分词结果列表
        """
        n = len(sentence)
        # dp[i] = (最大对数概率, 上一个位置)
        dp = [(float('-inf'), -1)] * (n + 1)
        dp[0] = (0.0, -1)

        # 记录每个位置使用的词
        best_word_at = {}  # {end_pos: word}

        for i in range(n):
            if dp[i][0] == float('-inf'):
                continue

            for j in dag.get(i, []):
                word = sentence[i:j + 1]

                # 计算概率：Bigram（如果可能）或Unigram
                prob = self._get_word_prob(word)

                # 对数概率相加
                log_prob = math.log(prob) if prob > 0 else float('-inf')
                new_prob = dp[i][0] + log_prob

                if new_prob > dp[j + 1][0]:
                    dp[j + 1] = (new_prob, i)
                    best_word_at[j + 1] = word

        # 回溯最优路径
        tokens = []
        pos = n
        while pos > 0:
            word = best_word_at.get(pos)
            if word is None:
                # 如果回溯失败，取单字
                word = sentence[pos - 1:pos]
            tokens.append(word)
            pos = dp[pos][1]

        tokens.reverse()
        return tokens

    def _get_word_prob(self, word: str) -> float:
        """获取词的概率，优先使用Unigram概率。

        Args:
            word: 目标词

        Returns:
            概率值
        """
        prob = self.lm.unigram_prob(word)
        if prob > 0:
            return prob
        # 如果词不在语言模型中，使用Laplace平滑后的概率
        return 1.0 / (self.lm.total_words + self.lm.vocab_size)

    def _pre_segment(self, text: str) -> List:
        """预分割文本为中文片段和非中文片段。

        Args:
            text: 输入文本

        Returns:
            片段列表，每项为 (type, text)
        """
        import re
        DIGIT_RE = re.compile(r'[0-9]+(?:\.[0-9]+)*')
        ENGLISH_RE = re.compile(r'[a-zA-Z]+')

        if not text:
            return []

        tokens = []
        i = 0
        while i < len(text):
            ch = text[i]
            # 数字
            if ch.isdigit() or (ch == '.' and i + 1 < len(text) and text[i + 1].isdigit()):
                m = DIGIT_RE.match(text, i)
                if m:
                    tokens.append(('DIGIT', m.group()))
                    i = m.end()
                    continue
            # 英文
            if ch.isascii() and ch.isalpha():
                m = ENGLISH_RE.match(text, i)
                if m:
                    tokens.append(('ENGLISH', m.group()))
                    i = m.end()
                    continue
            # 中文
            if '\u4e00' <= ch <= '\u9fff' or '\u3000' <= ch <= '\u303f' or '\uff00' <= ch <= '\uffef':
                start = i
                while i < len(text) and (
                        '\u4e00' <= text[i] <= '\u9fff' or
                        '\u3000' <= text[i] <= '\u303f' or
                        '\uff00' <= text[i] <= '\uffef'):
                    i += 1
                tokens.append(('CHINESE', text[start:i]))
                continue
            # 其他
            tokens.append(('OTHER', ch))
            i += 1

        return tokens

    def tokenize(self, text: str) -> List[str]:
        """使用Viterbi算法进行分词。

        Args:
            text: 输入文本

        Returns:
            分词结果列表
        """
        if not text or not text.strip():
            return []

        # 预分割
        pre_tokens = self._pre_segment(text)

        result = []
        for token_type, token_text in pre_tokens:
            if token_type == 'CHINESE':
                if not token_text:
                    continue
                # 构建DAG
                dag = self._build_dag(token_text)
                # Viterbi搜索
                tokens = self._viterbi_search(token_text, dag)
                result.extend(tokens)
            else:
                if token_text.strip():
                    result.append(token_text)

        return result
