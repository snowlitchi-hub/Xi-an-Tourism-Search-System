# -*- coding: utf-8 -*-
"""
关键词融合评测模块 - 西安市旅游智能检索系统（第三阶段C）

对比TF-IDF、TextRank、Fusion三者的关键词抽取效果。
"""

import logging
import random
from typing import List, Dict, Any, Set
from collections import Counter
from tqdm import tqdm

logger = logging.getLogger(__name__)

# 实际词汇量（IDF词表大小），作为词汇覆盖率分母
ACTUAL_VOCAB_SIZE = 9303


class FusionEvaluator:
    """关键词融合效果评测器。

    从结果中随机抽样500篇文档，对比TF-IDF、TextRank、Fusion三者的：
    - 平均关键词数
    - 唯一关键词数
    - 词汇覆盖率（唯一关键词数 / 实际词汇量9303）
    - 并集词汇量
    - Top50高频词对比

    Attributes:
        sample_size: 抽样文档数（默认500）
        seed: 随机种子（默认42）
    """

    def __init__(self, sample_size: int = 500, seed: int = 42):
        """初始化融合评测器。

        Args:
            sample_size: 抽样文档数（默认500）
            seed: 随机种子（默认42）
        """
        self.sample_size = sample_size
        self.seed = seed
        logger.info(
            f"FusionEvaluator初始化完成: sample_size={sample_size}, seed={seed}"
        )

    def evaluate(self, tfidf_results: List[Dict],
                 textrank_results: List[Dict],
                 fused_results: List[Dict],
                 runtime: float) -> Dict[str, Any]:
        """执行融合效果对比评测。

        对三种方法进行抽样对比，统计各项指标。

        Args:
            tfidf_results: TF-IDF结果列表
            textrank_results: TextRank结果列表
            fused_results: 融合结果列表
            runtime: 融合阶段总运行时间（秒）

        Returns:
            评测报告字典，包含各方法的统计指标对比
        """
        logger.info(
            f"开始融合评测，抽样 {self.sample_size} 篇文档..."
        )

        # 确保三个结果列表长度一致且按doc_id对齐
        min_len = min(len(tfidf_results), len(textrank_results), len(fused_results))
        logger.info(f"三种结果均共有 {min_len} 篇文档")

        # 基于TF-IDF的结果进行抽样
        random.seed(self.seed)
        sampled_indices = random.sample(range(min_len),
                                        min(self.sample_size, min_len))
        logger.info(f"实际抽样 {len(sampled_indices)} 篇文档")

        # 收集抽样结果
        tfidf_sampled = [tfidf_results[i] for i in sampled_indices]
        textrank_sampled = [textrank_results[i] for i in sampled_indices]
        fusion_sampled = [fused_results[i] for i in sampled_indices]

        # 分别统计各方法
        tfidf_stats = self._compute_stats(tfidf_sampled, "TF-IDF")
        textrank_stats = self._compute_stats(textrank_sampled, "TextRank")
        fusion_stats = self._compute_stats(fusion_sampled, "Fusion")

        # Top50高频词对比
        tfidf_top50 = self._get_top50(tfidf_sampled)
        textrank_top50 = self._get_top50(textrank_sampled)
        fusion_top50 = self._get_top50(fusion_sampled)

        # 组装报告
        report = {
            "sample_size": len(sampled_indices),
            "total_vocabulary": ACTUAL_VOCAB_SIZE,
            "tfidf": tfidf_stats,
            "textrank": textrank_stats,
            "fusion": fusion_stats,
            "top50_comparison": {
                "tfidf": tfidf_top50,
                "textrank": textrank_top50,
                "fusion": fusion_top50
            },
            "total_runtime_seconds": round(runtime, 4)
        }

        # 日志输出摘要
        logger.info(
            f"融合评测完成:\n"
            f"  TF-IDF: unique={tfidf_stats['unique_keywords']}, "
            f"coverage={tfidf_stats['coverage']}\n"
            f"  TextRank: unique={textrank_stats['unique_keywords']}, "
            f"coverage={textrank_stats['coverage']}\n"
            f"  Fusion: unique={fusion_stats['unique_keywords']}, "
            f"coverage={fusion_stats['coverage']}\n"
            f"  运行时间: {runtime:.2f}s"
        )

        return report

    def _compute_stats(self, sampled_results: List[Dict],
                       method_name: str) -> Dict[str, Any]:
        """计算某方法的统计指标。

        Args:
            sampled_results: 抽样后的结果列表
            method_name: 方法名称（仅用于日志）

        Returns:
            统计指标字典
        """
        keyword_counts = []
        all_keywords: Set[str] = set()

        for entry in sampled_results:
            keywords = entry.get('keywords', [])
            keyword_counts.append(len(keywords))
            for kw in keywords:
                word = kw.get('word', '')
                if word:
                    all_keywords.add(word)

        # 平均关键词数
        avg_keywords = (sum(keyword_counts) / len(keyword_counts)
                        if keyword_counts else 0.0)

        # 唯一关键词数
        unique_keywords = len(all_keywords)

        # 词汇覆盖率
        coverage = round(unique_keywords / ACTUAL_VOCAB_SIZE, 6)

        # 并集词汇量（与本方法自身无关，但为了接口一致保留）
        union_vocab = unique_keywords

        stats = {
            "avg_keywords_per_doc": round(avg_keywords, 4),
            "unique_keywords": unique_keywords,
            "coverage": coverage,
            "union_vocab": union_vocab
        }

        logger.debug(
            f"{method_name}: avg={avg_keywords:.2f}, "
            f"unique={unique_keywords}, coverage={coverage:.4f}"
        )

        return stats

    def _get_top50(self, sampled_results: List[Dict]) -> List[Dict]:
        """获取抽样结果中的Top50高频词。

        Args:
            sampled_results: 抽样后的结果列表

        Returns:
            Top50高频词列表，每项为 {"word": str, "count": int}
        """
        keyword_freq: Counter = Counter()

        for entry in sampled_results:
            for kw in entry.get('keywords', []):
                word = kw.get('word', '')
                if word:
                    keyword_freq[word] += 1

        return [
            {"word": word, "count": count}
            for word, count in keyword_freq.most_common(50)
        ]
