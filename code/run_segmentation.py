# -*- coding: utf-8 -*-
"""
主入口 - 西安市旅游检索系统分词系统

编排所有流程：
1. 读取配置和词典
2. 构建分词词典（领域词 + 高频词）
3. 重建N-Gram语言模型
4. 执行FMM/RMM/BMM分词
5. 执行Viterbi分词
6. 新词发现
7. 分词评测
"""

import json
import logging
import sys
import os
from typing import Set, List, Dict, Tuple

from tqdm import tqdm

# 确保code目录在Python路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from tokenizer import XiAnTokenizer
from language_model import NGramLanguageModel
from viterbi import ViterbiTokenizer
from new_word_discovery import NewWordDiscoverer
from evaluation import SegmentationEvaluator


def setup_logging():
    """配置日志系统，输出到控制台和文件。"""
    os.makedirs(config.LOG_DIR, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 控制台Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)

    # 文件Handler（追加到tokenization.log）
    file_handler = logging.FileHandler(
        config.SEGMENTATION_LOG_FILE, mode='a', encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def load_domain_words() -> Set[str]:
    """加载领域核心词表。

    Returns:
        领域词集合
    """
    logger = logging.getLogger(__name__)
    logger.info(f"加载领域词表: {config.DOMAIN_WORDS_FILE}")

    words = set()
    with open(config.DOMAIN_WORDS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if word:
                words.add(word)

    logger.info(f"加载领域词 {len(words)} 个")
    return words


def load_stopwords() -> Set[str]:
    """加载停用词表。

    Returns:
        停用词集合
    """
    logger = logging.getLogger(__name__)
    logger.info(f"加载停用词表: {config.STOPWORDS_FILE}")

    words = set()
    with open(config.STOPWORDS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if word:
                words.add(word)

    logger.info(f"加载停用词 {len(words)} 个")
    return words


def build_segmentation_dict(
    domain_words: Set[str],
    tokenized_file: str,
    min_freq: int = 3,
) -> Set[str]:
    """构建分词词典。

    将领域词表和tokenized_documents.json中高频词合并。

    Args:
        domain_words: 领域词集合
        tokenized_file: tokenized_documents.json路径
        min_freq: 最小词频阈值

    Returns:
        合并后的词典集合
    """
    logger = logging.getLogger(__name__)
    logger.info("开始构建分词词典...")

    # 从tokenized_documents.json中统计词频
    with open(tokenized_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    word_freq = {}
    for doc in tqdm(data, desc="统计词频"):
        for token in doc.get('tokens', []):
            token = token.strip()
            if token:
                word_freq[token] = word_freq.get(token, 0) + 1

    # 合并词典：领域词 + 高频词
    seg_dict = set(domain_words)
    for word, freq in word_freq.items():
        if freq >= min_freq:
            seg_dict.add(word)

    logger.info(
        f"分词词典构建完成: "
        f"领域词 {len(domain_words)} 个 + "
        f"高频词 {len(word_freq)} 个中的 {len(seg_dict) - len(domain_words)} 个 = "
        f"共 {len(seg_dict)} 个词"
    )
    return seg_dict


def segment_documents(
    tokenizer_fn,
    cleaned_file: str,
    output_file: str,
    desc: str = "分词",
) -> List[Dict]:
    """对清洗后的文档进行分词。

    读取cleaned_documents.json，对每个文档的content字段分词，
    保存结果到指定文件。

    Args:
        tokenizer_fn: 分词函数，接收text返回token列表
        cleaned_file: cleaned_documents.json路径
        output_file: 输出文件路径
        desc: 进度条描述

    Returns:
        分词结果列表
    """
    logger = logging.getLogger(__name__)
    logger.info(f"开始{desc}，输入: {cleaned_file}")

    with open(cleaned_file, 'r', encoding='utf-8') as f:
        documents = json.load(f)

    results = []
    for doc in tqdm(documents, desc=desc):
        doc_id = doc.get('doc_id', 0)
        content = doc.get('content', '')

        if not content:
            results.append({"doc_id": doc_id, "tokens": []})
            continue

        try:
            tokens = tokenizer_fn(content)
            results.append({"doc_id": doc_id, "tokens": tokens})
        except Exception as e:
            logger.warning(f"文档 {doc_id} 分词出错: {e}")
            results.append({"doc_id": doc_id, "tokens": []})

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    logger.info(f"{desc}完成，共处理 {len(results)} 篇文档，结果保存至: {output_file}")
    return results


def main():
    """主函数，执行所有分词流程。"""
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("XiAnTokenizer 中文分词系统启动")
    logger.info("=" * 60)

    # 确保输出目录存在
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    # ==================== 第一步：加载数据 ====================
    logger.info("-" * 40)
    logger.info("第一步：加载词典数据")
    logger.info("-" * 40)

    domain_words = load_domain_words()
    stopwords = load_stopwords()

    # ==================== 第二步：构建分词词典 ====================
    logger.info("-" * 40)
    logger.info("第二步：构建分词词典")
    logger.info("-" * 40)

    seg_dict = build_segmentation_dict(
        domain_words,
        config.TOKENIZED_DOCUMENTS,
        min_freq=config.MIN_WORD_FREQ_FOR_DICT,
    )
    logger.info(f"分词词典大小: {len(seg_dict)}")

    # ==================== 第三步：重建N-Gram语言模型 ====================
    logger.info("-" * 40)
    logger.info("第三步：重建N-Gram语言模型")
    logger.info("-" * 40)

    lm = NGramLanguageModel()
    lm.build_from_tokenized_documents(config.TOKENIZED_DOCUMENTS)
    logger.info(
        f"语言模型: 词表={lm.vocab_size}, "
        f"总词数={lm.total_words}"
    )

    # ==================== 第四步：FMM分词 ====================
    logger.info("-" * 40)
    logger.info("第四步：FMM分词")
    logger.info("-" * 40)

    fmm_tokenizer = XiAnTokenizer(seg_dict, stopwords)
    segment_documents(
        lambda text: fmm_tokenizer.tokenize(text, method='fmm'),
        config.CLEANED_DOCUMENTS,
        config.FMM_RESULT,
        desc="FMM分词",
    )

    # ==================== 第五步：RMM分词 ====================
    logger.info("-" * 40)
    logger.info("第五步：RMM分词")
    logger.info("-" * 40)

    rmm_tokenizer = XiAnTokenizer(seg_dict, stopwords)
    segment_documents(
        lambda text: rmm_tokenizer.tokenize(text, method='rmm'),
        config.CLEANED_DOCUMENTS,
        config.RMM_RESULT,
        desc="RMM分词",
    )

    # ==================== 第六步：BMM分词 ====================
    logger.info("-" * 40)
    logger.info("第六步：BMM分词")
    logger.info("-" * 40)

    bmm_tokenizer = XiAnTokenizer(seg_dict, stopwords)
    segment_documents(
        lambda text: bmm_tokenizer.tokenize(text, method='bmm'),
        config.CLEANED_DOCUMENTS,
        config.BMM_RESULT,
        desc="BMM分词",
    )

    # ==================== 第七步：Viterbi分词 ====================
    logger.info("-" * 40)
    logger.info("第七步：Viterbi分词")
    logger.info("-" * 40)

    viterbi_tokenizer = ViterbiTokenizer(seg_dict, lm)
    segment_documents(
        viterbi_tokenizer.tokenize,
        config.CLEANED_DOCUMENTS,
        config.VITERBI_RESULT,
        desc="Viterbi分词",
    )

    # ==================== 第八步：新词发现 ====================
    logger.info("-" * 40)
    logger.info("第八步：新词发现")
    logger.info("-" * 40)

    discoverer = NewWordDiscoverer(
        min_freq=config.NWD_MIN_FREQ,
        min_pmi=config.NWD_MIN_PMI,
        min_entropy=config.NWD_MIN_ENTROPY,
        candidate_length=config.NWD_CANDIDATE_LENGTH,
        top_k=config.NWD_TOP_K,
    )
    discoverer.discover_from_tokenized(
        config.TOKENIZED_DOCUMENTS,
        config.CLEANED_DOCUMENTS,
        seg_dict,
        config.NEW_WORDS_FILE,
    )

    # ==================== 第九步：分词评测 ====================
    logger.info("-" * 40)
    logger.info("第九步：分词评测")
    logger.info("-" * 40)

    evaluator = SegmentationEvaluator(
        domain_words=domain_words,
        stopwords=stopwords,
        language_model=lm,
        sample_size=config.EVAL_SAMPLE_SIZE,
        seed=config.RANDOM_SEED,
    )
    report = evaluator.evaluate(
        config.CLEANED_DOCUMENTS,
        config.SEGMENTATION_REPORT,
    )

    # ==================== 完成 ====================
    logger.info("=" * 60)
    logger.info("XiAnTokenizer 分词系统执行完毕!")
    logger.info(f"输出文件目录: {config.OUTPUT_DIR}")
    logger.info(f"日志文件: {config.SEGMENTATION_LOG_FILE}")
    logger.info("=" * 60)

    # 打印评测摘要
    logger.info("评测摘要:")
    for name, stats in report.get('results', {}).items():
        logger.info(
            f"  {name}: 平均词数={stats['avg_word_count']:.2f}, "
            f"单字率={stats['single_char_ratio']:.4f}, "
            f"OOV率={stats['oov_ratio']:.4f}, "
            f"耗时={stats['total_time_seconds']:.2f}s"
        )


if __name__ == '__main__':
    main()
