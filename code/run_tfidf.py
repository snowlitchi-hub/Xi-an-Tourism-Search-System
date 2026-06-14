# -*- coding: utf-8 -*-
"""
TF-IDF关键词抽取系统主入口 - 西安市旅游智能检索系统（第三阶段A）

编排完整的TF-IDF计算流程：
1. 加载配置
2. 加载分词结果（viterbi_result_v2.json）
3. 计算TF/DF/IDF
4. 计算每篇文档的TF-IDF（Top20）
5. 生成全局关键词排行榜（Top500）
6. 生成景区关键词画像
7. 评测
8. 导出所有结果
"""

import logging
import time
import sys
import os

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from tfidf import TFIDFCalculator
from keyword_profile import EntityKeywordProfiler
from evaluation import TFIDFEvaluator


def setup_logging():
    """配置日志系统：同时输出到控制台和日志文件。

    控制台输出INFO级别（带颜色），
    文件输出DEBUG级别。
    """
    log_dir = os.path.dirname(config.TFIDF_LOG_FILE)
    os.makedirs(log_dir, exist_ok=True)

    # 根logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # 清除已有handler，避免重复
    logger.handlers.clear()

    # 文件handler（DEBUG级别）
    file_handler = logging.FileHandler(config.TFIDF_LOG_FILE, mode='w', encoding='utf-8')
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


def main():
    """TF-IDF关键词抽取系统主流程。"""
    # 记录开始时间
    start_time = time.time()

    # 设置日志
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("TF-IDF关键词抽取系统启动")
    logger.info(f"TF方法: {config.TF_METHOD}")
    logger.info(f"每篇TopK: {config.TOP_K_KEYWORDS}")
    logger.info(f"全局TopK: {config.GLOBAL_TOP_K}")
    logger.info("=" * 60)

    try:
        # ==================== 1. 初始化计算器 ====================
        logger.info("[1/7] 初始化TF-IDF计算器...")
        calculator = TFIDFCalculator(
            stopwords_file=config.STOPWORDS_FILE,
            domain_words_file=config.DOMAIN_WORDS_FILE_V2,
        )

        # ==================== 2. 加载分词结果 ====================
        logger.info("[2/7] 加载分词结果...")
        documents = calculator.load_tokenized_documents(config.VITERBI_RESULT_V2)
        total_docs = len(documents)
        logger.info(f"加载完成: {total_docs}篇文档")

        # ==================== 3. 计算TF、DF、IDF ====================
        logger.info("[3/7] 计算TF、DF、IDF...")

        # 3a. 计算TF
        logger.info("  3a. 计算TF...")
        tf_stats = calculator.compute_tf(documents)
        calculator.export_json(tf_stats, config.TF_STATISTICS)

        # 3b. 计算DF
        logger.info("  3b. 计算DF...")
        df_stats = calculator.compute_df(documents)
        calculator.export_json(df_stats, config.DF_STATISTICS)

        # 3c. 计算IDF
        logger.info("  3c. 计算IDF...")
        idf_stats = calculator.compute_idf(df_stats, total_docs)
        calculator.export_json(idf_stats, config.IDF_STATISTICS)

        # ==================== 4. 计算TF-IDF ====================
        logger.info("[4/7] 计算每篇文档TF-IDF关键词...")
        tfidf_results = calculator.compute_tfidf(documents, idf_stats)
        calculator.export_json(tfidf_results, config.TFIDF_KEYWORDS)

        # 释放内存：删除不再需要的原始文档和IDF
        del documents

        # ==================== 5. 生成全局关键词排行榜 ====================
        logger.info("[5/7] 生成全局关键词排行榜...")
        global_keywords = calculator.compute_global_keywords(
            tfidf_results, top_k=config.GLOBAL_TOP_K
        )
        calculator.export_json(global_keywords, config.GLOBAL_KEYWORDS)

        # ==================== 6. 生成景区关键词画像 ====================
        logger.info("[6/7] 生成景区关键词画像...")
        # 重新加载分词结果用于景区画像
        documents_for_profile = calculator.load_tokenized_documents(
            config.VITERBI_RESULT_V2
        )

        profiler = EntityKeywordProfiler()
        profiles = profiler.build_profiles(
            tfidf_results,
            documents_for_profile,
            config.ENTITY_LIST,
            top_k=10,
        )
        profiler.export_profiles(config.ENTITY_PROFILES)

        # 释放内存
        del documents_for_profile

        # ==================== 7. 评测 ====================
        logger.info("[7/7] 生成评测报告...")
        elapsed_time = time.time() - start_time

        # 获取实际词汇量（IDF词表长度）
        import json as _json
        with open(config.IDF_STATISTICS, 'r', encoding='utf-8') as _f:
            _idf_data = _json.load(_f)
        _actual_vocab = len(_idf_data)
        _idf_data = None  # 释放

        evaluator = TFIDFEvaluator(
            sample_size=config.EVAL_SAMPLE_SIZE,
            seed=config.RANDOM_SEED,
        )
        evaluation_report = evaluator.evaluate(
            tfidf_results,
            global_keywords,
            elapsed_time,
            total_docs,
            total_vocab=_actual_vocab,
        )

        # 保存评测报告
        calculator.export_json(evaluation_report, config.TFIDF_EVALUATION)

        # ==================== 完成 ====================
        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("TF-IDF关键词抽取完成！")
        logger.info(f"总耗时: {total_time:.2f}秒")
        logger.info(f"处理文档数: {total_docs}")
        logger.info(f"输出文件:")
        logger.info(f"  - TF统计: {config.TF_STATISTICS}")
        logger.info(f"  - DF统计: {config.DF_STATISTICS}")
        logger.info(f"  - IDF统计: {config.IDF_STATISTICS}")
        logger.info(f"  - TF-IDF关键词: {config.TFIDF_KEYWORDS}")
        logger.info(f"  - 全局关键词: {config.GLOBAL_KEYWORDS}")
        logger.info(f"  - 景区画像: {config.ENTITY_PROFILES}")
        logger.info(f"  - 评测报告: {config.TFIDF_EVALUATION}")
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
    import json  # 用于异常处理中的JSON错误捕获
    main()
