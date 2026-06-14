# -*- coding: utf-8 -*-
"""
评测模块 - 西安市旅游检索系统分词评测

从cleaned_documents.json中随机抽取文档，
使用各分词器进行分词，统计平均词数、单字率、OOV率、运行时间。
"""

import json
import random
import time
import logging
from typing import Dict, List, Set, Any
from collections import Counter

import jieba
from tqdm import tqdm

from tokenizer import XiAnTokenizer
from viterbi import ViterbiTokenizer
from language_model import NGramLanguageModel

logger = logging.getLogger(__name__)


class SegmentationEvaluator:
    """分词评测器。

    对各分词器进行评测，统计指标：
    - 平均词数
    - 单字率
    - OOV率
    - 运行时间

    Attributes:
        domain_words: 领域词典
        domain_words_set: 领域词典集合
        stopwords: 停用词集合
        language_model: 语言模型（用于Viterbi）
        sample_size: 抽样数量
        seed: 随机种子
    """

    def __init__(
        self,
        domain_words: Set[str],
        stopwords: Set[str],
        language_model: NGramLanguageModel = None,
        sample_size: int = 500,
        seed: int = 42,
    ):
        """初始化评测器。

        Args:
            domain_words: 领域词典集合
            stopwords: 停用词集合
            language_model: 语言模型
            sample_size: 抽样文档数
            seed: 随机种子
        """
        self.domain_words = domain_words
        self.stopwords = stopwords
        self.lm = language_model
        self.sample_size = sample_size
        self.seed = seed

    def evaluate(self, cleaned_file: str, report_file: str) -> Dict[str, Any]:
        """执行分词评测。

        从cleaned_documents.json中随机抽取文档，
        使用jieba、FMM、RMM、BMM、Viterbi分别分词并统计指标。

        Args:
            cleaned_file: cleaned_documents.json路径
            report_file: 评测报告输出路径

        Returns:
            评测报告字典
        """
        logger.info(f"开始分词评测，抽样 {self.sample_size} 篇文档...")

        # 读取清洗文档
        with open(cleaned_file, 'r', encoding='utf-8') as f:
            all_docs = json.load(f)

        # 随机抽样
        random.seed(self.seed)
        sampled_docs = random.sample(all_docs, min(self.sample_size, len(all_docs)))
        logger.info(f"实际抽样 {len(sampled_docs)} 篇文档")

        # 提取content字段
        contents = [doc.get('content', '') for doc in sampled_docs]
        # 过滤空内容
        contents = [c for c in contents if c.strip()]
        logger.info(f"有效文档数（非空）: {len(contents)}")

        if not contents:
            raise ValueError("没有有效的文档内容用于评测")

        # 获取总词表大小（从语言模型或领域词）
        vocab_size = len(self.domain_words)
        if self.lm and self.lm.vocab_size > 0:
            vocab_size = self.lm.vocab_size

        # 初始化分词器
        fmm_tokenizer = XiAnTokenizer(self.domain_words, self.stopwords)
        rmm_tokenizer = XiAnTokenizer(self.domain_words, self.stopwords)
        bmm_tokenizer = XiAnTokenizer(self.domain_words, self.stopwords)
        viterbi_tokenizer = ViterbiTokenizer(self.domain_words, self.lm) if self.lm else None

        # 定义要评测的分词器
        tokenizers = {
            'jieba': self._tokenize_jieba,
            'fmm': lambda text: fmm_tokenizer.tokenize(text, method='fmm'),
            'rmm': lambda text: rmm_tokenizer.tokenize(text, method='rmm'),
            'bmm': lambda text: bmm_tokenizer.tokenize(text, method='bmm'),
        }
        if viterbi_tokenizer:
            tokenizers['viterbi'] = viterbi_tokenizer.tokenize

        # 执行评测
        results = {}
        for name, tokenize_fn in tokenizers.items():
            logger.info(f"评测分词器: {name}")
            all_tokens = []
            start_time = time.time()

            for content in tqdm(contents, desc=f"{name}分词"):
                try:
                    tokens = tokenize_fn(content)
                    all_tokens.append(tokens)
                except Exception as e:
                    logger.warning(f"{name} 分词出错: {e}")
                    all_tokens.append([])

            elapsed = time.time() - start_time

            # 统计指标
            stats = self._compute_statistics(all_tokens, name)
            stats['total_time_seconds'] = round(elapsed, 4)

            results[name] = stats
            logger.info(
                f"{name}: avg_words={stats['avg_word_count']:.2f}, "
                f"single_char_ratio={stats['single_char_ratio']:.4f}, "
                f"oov_ratio={stats['oov_ratio']:.4f}, "
                f"time={stats['total_time_seconds']:.2f}s"
            )

        # 组装报告
        report = {
            "total_documents": len(contents),
            "vocabulary_size": vocab_size,
            "domain_words_count": len(self.domain_words),
            "results": results,
        }

        # 保存报告
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        logger.info(f"评测报告已保存至: {report_file}")
        return report

    def _tokenize_jieba(self, text: str) -> List[str]:
        """使用jieba进行分词。

        Args:
            text: 输入文本

        Returns:
            分词结果
        """
        # 不使用HMM模式，以保持确定性
        return list(jieba.cut(text, use_paddle=False))

    def _compute_statistics(self, all_tokens: List[List[str]], tokenizer_name: str) -> Dict[str, float]:
        """计算分词统计指标。

        Args:
            all_tokens: 所有文档的分词结果列表
            tokenizer_name: 分词器名称

        Returns:
            统计指标字典
        """
        total_words = sum(len(tokens) for tokens in all_tokens)
        total_docs = len(all_tokens)

        # 平均词数
        avg_word_count = total_words / total_docs if total_docs > 0 else 0.0

        # 单字率
        single_chars = 0
        for tokens in all_tokens:
            for w in tokens:
                if len(w) == 1 and '\u4e00' <= w <= '\u9fff':
                    single_chars += 1
        single_char_ratio = single_chars / total_words if total_words > 0 else 0.0

        # OOV率
        oov_count = 0
        for tokens in all_tokens:
            for w in tokens:
                # 数字、英文、标点不计入OOV
                if not w.strip():
                    continue
                if w[0].isdigit() or (len(w) == 1 and w.isascii() and not ('\u4e00' <= w <= '\u9fff')):
                    continue
                # 中文词检查是否在领域词典中
                if w not in self.domain_words:
                    oov_count += 1

        oov_ratio = oov_count / total_words if total_words > 0 else 0.0

        return {
            "avg_word_count": round(avg_word_count, 4),
            "single_char_ratio": round(single_char_ratio, 4),
            "oov_ratio": round(oov_ratio, 4),
        }


class TFIDFEvaluator:
    """TF-IDF关键词抽取评测器。

    对TF-IDF关键词抽取结果进行评测，统计指标：
    - 平均关键词数（每篇文档）
    - 唯一关键词数（全局去重）
    - 词汇覆盖率（关键词数 / 总词汇量）
    - Top50高频关键词
    - 运行时间

    Attributes:
        sample_size: 抽样文档数
        seed: 随机种子
    """

    def __init__(self, sample_size: int = 500, seed: int = 42):
        """初始化TF-IDF评测器。

        Args:
            sample_size: 抽样文档数
            seed: 随机种子
        """
        self.sample_size = sample_size
        self.seed = seed

    def evaluate(self, tfidf_keywords: List[Dict],
                 global_keywords: List[Dict],
                 runtime: float,
                 total_docs: int,
                 total_vocab: int = None) -> Dict[str, Any]:
        """执行TF-IDF评测。

        从TF-IDF结果中随机抽样，统计各项指标。

        Args:
            tfidf_keywords: TF-IDF完整结果
            global_keywords: 全局关键词排行榜
            runtime: 总运行时间（秒）
            total_docs: 总文档数
            total_vocab: 总词汇量

        Returns:
            评测报告字典
        """
        logger.info(f"开始TF-IDF评测，抽样 {self.sample_size} 篇文档...")

        # 随机抽样
        random.seed(self.seed)
        sampled = random.sample(tfidf_keywords,
                                min(self.sample_size, len(tfidf_keywords)))
        logger.info(f"实际抽样 {len(sampled)} 篇文档")

        # 统计指标
        keyword_counts = []
        all_keywords = set()
        keyword_freq = Counter()

        for entry in sampled:
            keywords = entry.get('keywords', [])
            keyword_counts.append(len(keywords))
            for kw in keywords:
                word = kw['word']
                all_keywords.add(word)
                keyword_freq[word] += 1

        # 平均关键词数
        avg_keywords = (sum(keyword_counts) / len(keyword_counts)
                        if keyword_counts else 0.0)

        # 唯一关键词数
        unique_keywords = len(all_keywords)

        # 词汇覆盖率（使用真实词汇量作为分母）
        if total_vocab is None:
            total_vocab = max(len(global_keywords), 1)  # fallback
        coverage = round(unique_keywords / total_vocab, 6)

        # Top50高频关键词
        top50 = [{"word": word, "count": count}
                 for word, count in keyword_freq.most_common(50)]

        # 组装报告
        report = {
            "total_documents": total_docs,
            "sample_size": len(sampled),
            "avg_keywords_per_doc": round(avg_keywords, 4),
            "unique_keywords": unique_keywords,
            "vocabulary_coverage": coverage,
            "total_vocabulary": total_vocab,
            "top50_high_freq_keywords": top50,
            "total_runtime_seconds": round(runtime, 4),
        }

        logger.info(
            f"TF-IDF评测完成: avg_keywords={avg_keywords:.2f}, "
            f"unique={unique_keywords}, coverage={coverage:.4f}, "
            f"time={runtime:.2f}s"
        )
        return report
