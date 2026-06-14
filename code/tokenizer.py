# -*- coding: utf-8 -*-
"""
XiAnTokenizer - 西安市旅游检索系统中文分词器

提供正向最大匹配(FMM)、逆向最大匹配(RMM)和双向最大匹配(BMM)算法。
支持中文、数字、英文混合文本的分词。
"""

import re
import logging
from typing import List, Set, Optional

logger = logging.getLogger(__name__)

# 数字和英文字母正则
DIGIT_RE = re.compile(r'[0-9]+(?:\.[0-9]+)*')
ENGLISH_RE = re.compile(r'[a-zA-Z]+')


class XiAnTokenizer:
    """西安旅游检索系统中文分词器。

    支持 FMM、RMM、BMM 三种匹配算法。
    匹配前会先将连续数字和英文作为整体预先分割。

    Attributes:
        word_dict: 分词词典（set）
        max_word_len: 词典中最长词的长度（字符数）
        stopwords: 停用词集合（可选）
    """

    def __init__(self, word_dict: Set[str], stopwords: Optional[Set[str]] = None):
        """初始化分词器。

        Args:
            word_dict: 分词词典，包含所有已知词
            stopwords: 停用词集合（可选）
        """
        self.word_dict = word_dict
        self.stopwords = stopwords or set()
        # 计算词典中最长词的长度（按字符数）
        self.max_word_len = max((len(w) for w in word_dict), default=5)

    def _pre_segment(self, text: str) -> List[str]:
        """预先将文本分割为中文片段和非中文片段（数字、英文、标点等）。

        连续数字（含小数点）作为一个token，
        连续英文字母作为一个token，
        标点符号作为单个token，
        中文字符序列保持连续待进一步分词。

        Args:
            text: 输入文本

        Returns:
            分割后的片段列表
        """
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
            # 英文字母
            if ch.isascii() and ch.isalpha():
                m = ENGLISH_RE.match(text, i)
                if m:
                    tokens.append(('ENGLISH', m.group()))
                    i = m.end()
                    continue
            # 中文字符
            if '\u4e00' <= ch <= '\u9fff' or '\u3000' <= ch <= '\u303f' or '\uff00' <= ch <= '\uffef':
                # 收集连续的中文字符
                start = i
                while i < len(text) and (
                        '\u4e00' <= text[i] <= '\u9fff' or
                        '\u3000' <= text[i] <= '\u303f' or
                        '\uff00' <= text[i] <= '\uffef'):
                    i += 1
                tokens.append(('CHINESE', text[start:i]))
                continue
            # 其他字符（标点、空格等）
            tokens.append(('OTHER', ch))
            i += 1

        return tokens

    def _fmm_chinese(self, text: str) -> List[str]:
        """对纯中文文本执行正向最大匹配(FMM)。

        Args:
            text: 纯中文文本（不含数字、英文）

        Returns:
            分词结果列表
        """
        if not text:
            return []

        tokens = []
        i = 0
        while i < len(text):
            matched = False
            # 从最长可能长度开始匹配
            for end in range(min(i + self.max_word_len, len(text)), i, -1):
                word = text[i:end]
                if word in self.word_dict:
                    tokens.append(word)
                    i = end
                    matched = True
                    break
            if not matched:
                # 单字作为未登录词
                tokens.append(text[i])
                i += 1
        return tokens

    def _rmm_chinese(self, text: str) -> List[str]:
        """对纯中文文本执行逆向最大匹配(RMM)。

        Args:
            text: 纯中文文本（不含数字、英文）

        Returns:
            分词结果列表（正向顺序）
        """
        if not text:
            return []

        tokens = []
        i = len(text)
        while i > 0:
            matched = False
            # 从最长可能长度开始匹配
            for start in range(max(0, i - self.max_word_len), i):
                word = text[start:i]
                if word in self.word_dict:
                    tokens.append(word)
                    i = start
                    matched = True
                    break
            if not matched:
                tokens.append(text[i - 1])
                i -= 1
        # RMM得到的是逆序结果，反转
        tokens.reverse()
        return tokens

    def _merge_segments(self, segments: List[str]) -> List[str]:
        """将预分割后的片段合并为最终分词结果。

        Args:
            segments: 分词后的片段列表（包含标点等）

        Returns:
            合并后的分词结果
        """
        result = []
        for seg in segments:
            # 过滤掉空白字符
            if seg.strip():
                result.append(seg)
        return result

    def _process_chinese_segment(self, text: str, method: str) -> List[str]:
        """处理中文片段。

        Args:
            text: 中文字符串
            method: 分词方法 ('fmm', 'rmm')

        Returns:
            分词结果
        """
        if not text:
            return []
        if method == 'fmm':
            return self._fmm_chinese(text)
        else:
            return self._rmm_chinese(text)

    def tokenize(self, text: str, method: str = 'fmm') -> List[str]:
        """对文本进行分词。

        Args:
            text: 输入文本
            method: 分词方法，可选 'fmm', 'rmm', 'bmm'

        Returns:
            分词结果列表

        Raises:
            ValueError: method参数无效时
        """
        if not text or not text.strip():
            return []

        if method not in ('fmm', 'rmm', 'bmm'):
            raise ValueError(f"无效的分词方法: {method}，可选: fmm, rmm, bmm")

        if method == 'bmm':
            return self.bidirectional_tokenize(text)

        # 预分割：将数字、英文、中文分开
        pre_tokens = self._pre_segment(text)

        result = []
        for token_type, token_text in pre_tokens:
            if token_type == 'CHINESE':
                # 对中文片段进行分词
                tokens = self._process_chinese_segment(token_text, method)
                result.extend(tokens)
            else:
                # 数字、英文、标点直接作为token
                if token_text.strip():
                    result.append(token_text)

        return result

    def bidirectional_tokenize(self, text: str) -> List[str]:
        """双向最大匹配(BMM)分词。

        分别执行FMM和RMM，根据规则选择最优结果：
        1. 词数少的优先
        2. 单字词数量少的优先
        3. 未登录词数量少的优先
        4. 默认选RMM

        Args:
            text: 输入文本

        Returns:
            最优分词结果
        """
        fmm_result = self.tokenize(text, method='fmm')
        rmm_result = self.tokenize(text, method='rmm')

        # 规则1：词数少的优先
        if len(fmm_result) != len(rmm_result):
            return fmm_result if len(fmm_result) < len(rmm_result) else rmm_result

        # 规则2：单字词数量少的优先
        fmm_single = sum(1 for w in fmm_result if len(w) == 1 and '\u4e00' <= w <= '\u9fff')
        rmm_single = sum(1 for w in rmm_result if len(w) == 1 and '\u4e00' <= w <= '\u9fff')
        if fmm_single != rmm_single:
            return fmm_result if fmm_single < rmm_single else rmm_result

        # 规则3：未登录词数量少的优先（不在词典中的词）
        fmm_oov = sum(1 for w in fmm_result if w not in self.word_dict and len(w) > 0 and '\u4e00' <= w[0] <= '\u9fff')
        rmm_oov = sum(1 for w in rmm_result if w not in self.word_dict and len(w) > 0 and '\u4e00' <= w[0] <= '\u9fff')
        if fmm_oov != rmm_oov:
            return fmm_result if fmm_oov < rmm_oov else rmm_result

        # 规则4：默认选RMM
        return rmm_result

    def tokenize_document(self, text: str, method: str = 'fmm') -> List[str]:
        """分词并过滤停用词。

        Args:
            text: 输入文本
            method: 分词方法

        Returns:
            过滤停用词后的分词结果
        """
        tokens = self.tokenize(text, method)
        # 过滤停用词和空白
        return [t for t in tokens if t.strip() and t not in self.stopwords]
