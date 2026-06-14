# -*- coding: utf-8 -*-
"""
TextRank关键词抽取系统主入口 - 西安市旅游智能检索系统（第三阶段B）

编排完整的TextRank计算流程：
1. 加载配置与数据
2. 批量TextRank计算（含TF-IDF融合）
3. 全局关键词排行榜（Top500）
4. 景区关键词画像（Top20）
5. 评测报告生成
6. 导出所有结果
"""

import logging
import time
import sys
import os
import json
import random
from collections import Counter
from typing import List, Dict, Any

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from textrank import TextRankExtractor


def setup_logging():
    """配置日志系统：同时输出到控制台和日志文件。

    控制台输出INFO级别，
    文件输出DEBUG级别。
    """
    log_dir = os.path.dirname(config.TEXTRANK_LOG_FILE)
    os.makedirs(log_dir, exist_ok=True)

    # 根logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # 清除已有handler，避免重复
    logger.handlers.clear()

    # 文件handler（DEBUG级别）
    file_handler = logging.FileHandler(
        config.TEXTRANK_LOG_FILE, mode='w', encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # 控制台handler（INFO级别）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    return logger


def run_evaluation(textrank_results: List[Dict],
                   global_keywords: List[Dict],
                   runtime: float,
                   total_docs: int,
                   total_vocab: int = None) -> Dict[str, Any]:
    """执行TextRank关键词抽取评测。

    从结果中随机抽样500篇，统计：
    - 平均关键词数（每篇文档）
    - 唯一关键词数（全局去重）
    - 词汇覆盖率（基于实际过滤后词汇量）
    - Top50高频关键词
    - 总运行时间

    Args:
        textrank_results: TextRank完整结果
        global_keywords: 全局关键词排行榜
        runtime: 总运行时间（秒）
        total_docs: 总文档数
        total_vocab: 实际词汇量（过滤后），用于计算覆盖率

    Returns:
        评测报告字典
    """
    logger = logging.getLogger(__name__)
    logger.info("开始TextRank评测...")

    sample_size = min(config.EVAL_SAMPLE_SIZE, len(textrank_results))
    random.seed(config.RANDOM_SEED)
    sampled = random.sample(textrank_results, sample_size)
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

    # 词汇覆盖率（使用实际词汇量）
    if total_vocab is None:
        total_vocab = max(len(global_keywords), 1)  # fallback
    coverage = round(unique_keywords / total_vocab, 6)

    # Top50高频关键词
    top50 = [{"word": word, "count": count}
             for word, count in keyword_freq.most_common(50)]

    report = {
        "system": "TextRank关键词抽取系统",
        "total_documents": total_docs,
        "sample_size": sample_size,
        "avg_keywords_per_doc": round(avg_keywords, 4),
        "unique_keywords": unique_keywords,
        "vocabulary_coverage": coverage,
        "total_vocabulary": total_vocab,
        "total_global_keywords": len(global_keywords),
        "top50_high_freq_keywords": top50,
        "total_runtime_seconds": round(runtime, 4),
    }

    logger.info(
        f"TextRank评测完成: "
        f"avg_keywords={avg_keywords:.2f}, "
        f"unique={unique_keywords}, "
        f"coverage={coverage:.4f}, "
        f"time={runtime:.2f}s"
    )
    return report


def main():
    """TextRank关键词抽取系统主流程。"""
    # 记录开始时间
    start_time = time.time()

    # 设置日志
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("TextRank关键词抽取系统启动（第三阶段B）")
    logger.info(f"窗口大小: {config.TEXTRANK_WINDOW_SIZE}")
    logger.info(f"阻尼系数: {config.TEXTRANK_DAMPING}")
    logger.info(f"最大迭代: {config.TEXTRANK_MAX_ITER}")
    logger.info(f"收敛阈值: {config.TEXTRANK_CONVERGENCE}")
    logger.info(f"每篇TopK: {config.TEXTRANK_TOP_K}")
    logger.info(f"全局TopN: {config.TEXTRANK_GLOBAL_TOP_N}")
    logger.info(f"融合TF-IDF: {config.TEXTRANK_FUSE_TFIDF}")
    logger.info("=" * 60)

    try:
        # ==================== 1. 加载数据 ====================
        logger.info("[1/7] 加载数据...")

        # 加载停用词
        stopwords = TextRankExtractor.load_stopwords(config.STOPWORDS_FILE)

        # 加载领域词典
        domain_words = TextRankExtractor.load_domain_words(config.DOMAIN_WORDS_FILE_V2)

        # 加载分词结果
        documents = TextRankExtractor.load_tokenized_documents(config.VITERBI_RESULT_V2)
        total_docs = len(documents)

        # ==================== 2. 初始化抽取器 ====================
        logger.info("[2/7] 初始化TextRank抽取器...")
        extractor = TextRankExtractor(
            stopwords=stopwords,
            domain_words=domain_words,
            config=config,
        )

        # ==================== 3. 加载TF-IDF结果（可选） ====================
        logger.info("[3/7] 加载TF-IDF结果...")
        tfidf_results = None
        if config.TEXTRANK_FUSE_TFIDF:
            tfidf_results = TextRankExtractor.load_tfidf_results(config.TFIDF_KEYWORDS)
            if tfidf_results is not None:
                logger.info(f"  TF-IDF结果加载完成: {len(tfidf_results)}篇文档")
            else:
                logger.info("  未找到TF-IDF结果，跳过融合")
        else:
            logger.info("  TF-IDF融合未启用，跳过")

        # ==================== 4. 批量TextRank计算 ====================
        logger.info("[4/7] 批量TextRank计算...")
        textrank_results = extractor.process_documents(
            documents,
            tfidf_results=tfidf_results,
            top_k=config.TEXTRANK_TOP_K,
        )
        extractor.export_json(textrank_results, config.TEXTRANK_KEYWORDS)

        # 释放内存：删除TF-IDF结果和原始文档
        del tfidf_results
        del documents

        # ==================== 5. 计算全局关键词排行榜 ====================
        logger.info("[5/7] 计算全局关键词排行榜...")
        global_keywords = extractor.compute_global_keywords(
            textrank_results,
            top_n=config.TEXTRANK_GLOBAL_TOP_N,
        )
        extractor.export_json(global_keywords, config.TEXTRANK_GLOBAL)

        # ==================== 6. 生成景区关键词画像 ====================
        logger.info("[6/7] 生成景区关键词画像...")
        # 重新加载原始分词文档用于景区画像
        documents_for_profile = TextRankExtractor.load_tokenized_documents(
            config.VITERBI_RESULT_V2
        )

        entity_profiles = extractor.build_entity_profiles(
            textrank_results,
            documents_for_profile,
            config.ENTITY_LIST,
            top_k=20,
        )
        extractor.export_json(entity_profiles, config.TEXTRANK_ENTITY_PROFILES)

        # 释放内存
        del documents_for_profile

        # ==================== 7. 生成评测报告 ====================
        logger.info("[7/7] 生成评测报告...")
        elapsed_time = time.time() - start_time

        # 获取实际词汇量（IDF词表长度）
        import json as _json
        with open(config.IDF_STATISTICS, 'r', encoding='utf-8') as _f:
            _idf_data = _json.load(_f)
        _actual_vocab = len(_idf_data)
        _idf_data = None  # 释放

        evaluation_report = run_evaluation(
            textrank_results,
            global_keywords,
            elapsed_time,
            total_docs,
            total_vocab=_actual_vocab,
        )

        # 保存评测报告
        extractor.export_json(evaluation_report, config.TEXTRANK_EVALUATION)

        # ==================== 完成 ====================
        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("TextRank关键词抽取完成！")
        logger.info(f"总耗时: {total_time:.2f}秒")
        logger.info(f"处理文档数: {total_docs}")
        logger.info(f"输出文件:")
        logger.info(f"  - TextRank关键词: {config.TEXTRANK_KEYWORDS}")
        logger.info(f"  - 全局关键词排行: {config.TEXTRANK_GLOBAL}")
        logger.info(f"  - 景区关键词画像: {config.TEXTRANK_ENTITY_PROFILES}")
        logger.info(f"  - 评测报告: {config.TEXTRANK_EVALUATION}")
        logger.info(f"  - 运行日志: {config.TEXTRANK_LOG_FILE}")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"JSON解析错误: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"运行出错: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
