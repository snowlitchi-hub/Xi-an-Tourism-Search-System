# -*- coding: utf-8 -*-
"""
新词发现 - 西安市旅游检索系统

使用PMI（点互信息）衡量内部凝固度，
使用左右熵衡量边界自由度，
自动发现词典中未收录的高频候选新词。
"""

import math
import json
import logging
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)


class NewWordDiscoverer:
    """新词发现器。

    基于统计方法自动发现候选新词：
    1. 统计所有候选片段（2-6字）的频次
    2. 对高频片段计算PMI
    3. 对高PMI的片段计算左右熵
    4. 筛选PMI > 阈值且左右熵 > 阈值的作为新词

    Attributes:
        min_freq: 候选词最小出现频率
        min_pmi: 最小PMI阈值
        min_entropy: 最小左右熵阈值
        candidate_length: 候选词长度范围 (min_len, max_len)
        top_k: 最多返回的新词数量
    """

    def __init__(
        self,
        min_freq: int = 5,
        min_pmi: float = 3.0,
        min_entropy: float = 1.5,
        candidate_length: Tuple[int, int] = (2, 6),
        top_k: int = 200,
    ):
        """初始化新词发现器。

        Args:
            min_freq: 候选词最小出现频率
            min_pmi: 最小PMI阈值
            min_entropy: 最小左右熵阈值
            candidate_length: 候选词长度范围
            top_k: 最多返回的新词数量
        """
        self.min_freq = min_freq
        self.min_pmi = min_pmi
        self.min_entropy = min_entropy
        self.min_len, self.max_len = candidate_length
        self.top_k = top_k

    def discover(self, documents: List[str], existing_dict: set) -> List[Dict]:
        """从文档中发现新词。

        Args:
            documents: 文档文本列表
            existing_dict: 已有词典，用于排除已登录词

        Returns:
            新词列表，每项包含word, freq, pmi, left_entropy, right_entropy
        """
        logger.info("开始新词发现...")

        # 第一步：收集文本并统计字符n-gram
        all_text = self._collect_text(documents)
        logger.info(f"收集文本总长度: {len(all_text)} 字符")

        # 第二步：统计所有候选片段频次
        cand_counts = self._count_candidates(all_text)
        logger.info(f"候选片段数: {len(cand_counts)}")

        # 第三步：过滤低频和已登录词
        cand_counts = {
            word: count for word, count in cand_counts.items()
            if count >= self.min_freq and word not in existing_dict
        }
        logger.info(f"过滤后候选片段数: {len(cand_counts)}")

        # 第四步：按频率排序，只保留top_k*10个最高频的候选
        # 避免处理过多候选导致性能问题
        max_candidates = self.top_k * 10
        if len(cand_counts) > max_candidates:
            cand_counts = dict(sorted(cand_counts.items(), key=lambda x: -x[1])[:max_candidates])
            logger.info(f"按频率筛选后候选片段数: {len(cand_counts)}")

        # 第五步：统计字符频次（用于PMI计算）
        char_counts, _ = self._count_substrings(all_text, cand_counts)

        # 第六步：计算PMI和左右熵
        results = []
        for word, freq in tqdm(cand_counts.items(), desc="计算PMI和熵"):
            pmi = self._calculate_pmi(word, freq, char_counts, {})
            if pmi < self.min_pmi:
                continue

            left_entropy, right_entropy = self._calculate_entropy(all_text, word)
            if left_entropy < self.min_entropy and right_entropy < self.min_entropy:
                continue

            results.append({
                "word": word,
                "freq": freq,
                "pmi": round(pmi, 4),
                "left_entropy": round(left_entropy, 4),
                "right_entropy": round(right_entropy, 4),
            })

        # 按PMI排序，取top_k
        results.sort(key=lambda x: (-x['pmi'], -x['freq']))
        results = results[:self.top_k]

        logger.info(f"新词发现完成，共发现 {len(results)} 个候选新词")
        return results

    def _collect_text(self, documents: List[str]) -> str:
        """将所有文档拼接为一个文本。

        Args:
            documents: 文档列表

        Returns:
            拼接后的文本
        """
        # 只保留中文字符，并限制长度以避免内存溢出
        max_chars = 2000000  # 最多取200万字符
        texts = []
        total = 0
        for doc in documents:
            if not doc:
                continue
            # 提取中文字符
            for ch in doc:
                if '\u4e00' <= ch <= '\u9fff':
                    texts.append(ch)
                    total += 1
                    if total >= max_chars:
                        break
            if total >= max_chars:
                break
        return ''.join(texts)

    def _count_candidates(self, text: str) -> Dict[str, int]:
        """统计所有候选片段的频次（2-6字）。

        采用滑动窗口方式，只统计长度 = min_len 和 max_len 的片段以加速。

        Args:
            text: 输入文本

        Returns:
            {候选词: 频次}
        """
        counter = Counter()
        n = len(text)

        # 只统计长度为2和6的片段（代表最短和最长），减少计算量
        # 实际使用中，常见新词多为2-4字，故优先统计短片段
        lengths = [2, 3, 4] if self.max_len >= 4 else [self.min_len]

        for length in lengths:
            for i in range(n - length + 1):
                candidate = text[i:i + length]
                counter[candidate] += 1

        # 如果还有更长的词需要统计，补充5-6字
        if self.max_len >= 5:
            length = 5
            for i in range(n - length + 1):
                candidate = text[i:i + length]
                counter[candidate] += 1

        return dict(counter)

    def _count_substrings(self, text: str, candidates: Dict[str, int]) -> Tuple[Dict[str, int], Dict[str, int]]:
        """统计字符频次和候选词的子串频次。

        Args:
            text: 输入文本
            candidates: 候选词及频次

        Returns:
            (char_counts, substr_counts)
            char_counts: {单字: 频次}
            substr_counts: {子串: 频次}
        """
        char_counts = Counter(text)
        return dict(char_counts), {}

    def _calculate_pmi(self, word: str, freq: int,
                       char_counts: Dict[str, int],
                       substr_counts: Dict[str, int]) -> float:
        """计算点互信息(PMI)。

        对于多字词，计算所有可能切分的平均PMI。
        PMI(word) = min over splits of log(P(word) / (P(left) * P(right)))

        Args:
            word: 候选词
            freq: 词频
            char_counts: 字符频次
            substr_counts: 子串频次（未使用，保留接口）

        Returns:
            PMI值
        """
        total_chars = sum(char_counts.values())
        if total_chars == 0:
            return 0.0

        n = len(word)
        p_word = freq / total_chars

        # 对2字词
        if n == 2:
            c1 = char_counts.get(word[0], 0)
            c2 = char_counts.get(word[1], 0)
            if c1 == 0 or c2 == 0:
                return 0.0
            p_left = c1 / total_chars
            p_right = c2 / total_chars
            if p_left == 0 or p_right == 0:
                return 0.0
            return math.log(p_word / (p_left * p_right), 2)

        # 对多字词，计算所有二分切分的平均PMI
        pmi_values = []
        for split_pos in range(1, n):
            left = word[:split_pos]
            right = word[split_pos:]

            # 使用字符频次的乘积近似
            p_left = 1.0
            for ch in left:
                c = char_counts.get(ch, 0)
                if c == 0:
                    p_left = 0
                    break
                p_left *= (c / total_chars)

            p_right = 1.0
            for ch in right:
                c = char_counts.get(ch, 0)
                if c == 0:
                    p_right = 0
                    break
                p_right *= (c / total_chars)

            if p_left > 0 and p_right > 0 and p_word > 0:
                pmi = math.log(p_word / (p_left * p_right), 2)
                pmi_values.append(pmi)

        return min(pmi_values) if pmi_values else 0.0

    def _calculate_entropy(self, text: str, word: str) -> Tuple[float, float]:
        """计算左右熵。

        左熵：H(left) = -sum P(left_char) * log P(left_char)
        右熵同理。

        Args:
            text: 输入文本
            word: 目标词

        Returns:
            (left_entropy, right_entropy)
        """
        left_chars = Counter()
        right_chars = Counter()

        # 在文本中查找所有出现位置
        start = 0
        while True:
            pos = text.find(word, start)
            if pos == -1:
                break

            # 左邻字符
            if pos > 0:
                left_chars[text[pos - 1]] += 1

            # 右邻字符
            if pos + len(word) < len(text):
                right_chars[text[pos + len(word)]] += 1

            start = pos + 1

        left_entropy = self._compute_entropy(left_chars)
        right_entropy = self._compute_entropy(right_chars)

        return left_entropy, right_entropy

    @staticmethod
    def _compute_entropy(char_counter: Counter) -> float:
        """计算信息熵。

        Args:
            char_counter: 字符计数

        Returns:
            熵值
        """
        total = sum(char_counter.values())
        if total == 0:
            return 0.0

        entropy = 0.0
        for count in char_counter.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log(p, 2)

        return entropy

    def discover_from_tokenized(self, tokenized_file: str, cleaned_file: str,
                                 existing_dict: set, output_file: str) -> List[Dict]:
        """从已分词文档和清洗文档中发现新词。

        Args:
            tokenized_file: tokenized_documents.json路径
            cleaned_file: cleaned_documents.json路径
            existing_dict: 已有词典
            output_file: 输出文件路径

        Returns:
            新词列表
        """
        # 从cleaned_documents.json中读取原始文本
        logger.info(f"读取清洗文档: {cleaned_file}")
        documents = []
        with open(cleaned_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for doc in data:
            content = doc.get('content', '')
            if content:
                documents.append(content)

        logger.info(f"读取了 {len(documents)} 篇文档用于新词发现")

        # 执行新词发现
        new_words = self.discover(documents, existing_dict)

        # 保存结果
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(new_words, f, ensure_ascii=False, indent=2)

        logger.info(f"新词发现结果已保存至: {output_file}")
        return new_words
