# -*- coding: utf-8 -*-
"""
关键词融合抽取系统主入口 - 西安市旅游智能检索系统（第三阶段C）

编排完整的关键词融合流程：
1. 加载TF-IDF和TextRank关键词结果
2. 归一化（分别保存normalized_tfidf.json和normalized_textrank.json）
3. 文档级融合 → final_keywords.json
4. 全局融合排行 → global_final_keywords.json
5. 景区画像融合 → entity_fusion_profiles.json
6. 评测 → fusion_evaluation_report.json
"""

import logging
import time
import sys
import os

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from keyword_fusion import KeywordFusion
from fusion_evaluation import FusionEvaluator


def setup_logging():
    """配置日志系统：同时输出到控制台和日志文件。

    控制台输出INFO级别，
    文件输出DEBUG级别。
    """
    log_dir = os.path.dirname(config.FUSION_LOG_FILE)
    os.makedirs(log_dir, exist_ok=True)

    # 根logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # 清除已有handler，避免重复
    logger.handlers.clear()

    # 文件handler（DEBUG级别）
    file_handler = logging.FileHandler(config.FUSION_LOG_FILE, mode='w',
                                       encoding='utf-8')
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
    """关键词融合系统主流程。"""
    # 记录开始时间
    start_time = time.time()

    # 设置日志
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("关键词融合抽取系统启动（第三阶段C）")
    logger.info(f"融合权重: TF-IDF={config.FUSION_WEIGHT_TFIDF}, "
                f"TextRank={config.FUSION_WEIGHT_TEXTRANK}")
    logger.info(f"每篇TopK: {config.FUSION_TOP_K}")
    logger.info(f"全局TopN: {config.FUSION_GLOBAL_TOP_N}")
    logger.info("=" * 60)

    try:
        # ==================== 1. 初始化融合器 ====================
        logger.info("[1/6] 初始化关键词融合器...")
        fusion = KeywordFusion(
            weight_tfidf=config.FUSION_WEIGHT_TFIDF,
            weight_textrank=config.FUSION_WEIGHT_TEXTRANK,
            top_k=config.FUSION_TOP_K,
        )

        # ==================== 2. 加载TF-IDF和TextRank结果 ====================
        logger.info("[2/6] 加载TF-IDF和TextRank关键词结果...")

        tfidf_results = fusion.load_json(config.TFIDF_KEYWORDS)
        textrank_results = fusion.load_json(config.TEXTRANK_KEYWORDS)

        logger.info(f"TF-IDF结果: {len(tfidf_results)}篇文档")
        logger.info(f"TextRank结果: {len(textrank_results)}篇文档")

        if len(tfidf_results) != len(textrank_results):
            logger.error(
                f"结果数量不匹配: TF-IDF={len(tfidf_results)}, "
                f"TextRank={len(textrank_results)}"
            )
            sys.exit(1)

        total_docs = len(tfidf_results)

        # ==================== 3. 归一化并保存 ====================
        logger.info("[3/6] 对TF-IDF和TextRank分数进行Min-Max归一化...")

        logger.info("  - 归一化TF-IDF分数...")
        normalized_tfidf = []
        for entry in tfidf_results:
            normalized_kws = fusion.normalize_scores(entry.get('keywords', []))
            normalized_tfidf.append({
                "doc_id": entry['doc_id'],
                "keywords": normalized_kws
            })
        fusion.export_json(normalized_tfidf, config.NORMALIZED_TFIDF)

        logger.info("  - 归一化TextRank分数...")
        normalized_textrank = []
        for entry in textrank_results:
            normalized_kws = fusion.normalize_scores(entry.get('keywords', []))
            normalized_textrank.append({
                "doc_id": entry['doc_id'],
                "keywords": normalized_kws
            })
        fusion.export_json(normalized_textrank, config.NORMALIZED_TEXTRANK)

        # ==================== 4. 文档级融合 ====================
        logger.info("[4/6] 文档级关键词融合...")
        # 注意：fuse_all_documents内部会做归一化+融合，但我们已保存归一化结果
        # 这里直接用原始结果（fuse_all_documents会再次归一化，行为一致）
        fused_results = fusion.fuse_all_documents(tfidf_results, textrank_results)
        fusion.export_json(fused_results, config.FINAL_KEYWORDS)

        # ==================== 5. 全局融合排行榜 ====================
        logger.info("[5/6] 全局融合排行榜...")
        global_fusion = fusion.compute_global_fusion(
            fused_results,
            top_n=config.FUSION_GLOBAL_TOP_N,
            min_doc_count=config.FUSION_MIN_DOC_COUNT,
        )
        fusion.export_json(global_fusion, config.GLOBAL_FINAL_KEYWORDS)

        # ==================== 6. 景区画像融合 ====================
        logger.info("[6/7] 景区画像融合...")
        tfidf_profiles = fusion.load_json(config.ENTITY_PROFILES)
        textrank_profiles = fusion.load_json(config.TEXTRANK_ENTITY_PROFILES)

        entity_fusion = fusion.fuse_entity_profiles(tfidf_profiles, textrank_profiles)
        fusion.export_json(entity_fusion, config.ENTITY_FUSION_PROFILES)

        # ==================== 7. 评测 ====================
        logger.info("[7/7] 生成融合评测报告...")
        elapsed_time = time.time() - start_time

        evaluator = FusionEvaluator(
            sample_size=config.EVAL_SAMPLE_SIZE,
            seed=config.RANDOM_SEED,
        )
        # 评测使用原始TF-IDF和TextRank结果，以及融合结果
        evaluation_report = evaluator.evaluate(
            tfidf_results,
            textrank_results,
            fused_results,
            elapsed_time,
        )

        fusion.export_json(evaluation_report, config.FUSION_EVALUATION)

        # ==================== 完成 ====================
        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("关键词融合抽取完成！")
        logger.info(f"总耗时: {total_time:.2f}秒")
        logger.info(f"处理文档数: {total_docs}")
        logger.info(f"输出文件:")
        logger.info(f"  - 归一化TF-IDF: {config.NORMALIZED_TFIDF}")
        logger.info(f"  - 归一化TextRank: {config.NORMALIZED_TEXTRANK}")
        logger.info(f"  - 融合关键词: {config.FINAL_KEYWORDS}")
        logger.info(f"  - 全局融合排行: {config.GLOBAL_FINAL_KEYWORDS}")
        logger.info(f"  - 景区融合画像: {config.ENTITY_FUSION_PROFILES}")
        logger.info(f"  - 融合评测报告: {config.FUSION_EVALUATION}")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"JSON解析错误: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"配置错误: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"运行出错: {e}")
        sys.exit(1)


if __name__ == '__main__':
    import json  # 用于异常处理中的JSON错误捕获
    main()
