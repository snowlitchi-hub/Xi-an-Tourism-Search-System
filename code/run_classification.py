# -*- coding: utf-8 -*-
"""
朴素贝叶斯文本分类系统主入口 - 西安市旅游智能检索系统（第五阶段A）

编排完整的分类流程：
1. 加载配置
2. 加载分词结果
3. 构建弱监督标签（pseudo_labels.json）
4. 划分训练/测试集
5. 训练朴素贝叶斯模型
6. 分类评测
7. 对全量文档预测（document_categories.json）
8. 统计类别分布
9. 生成类别关键词画像
10. 保存所有输出
"""

import json
import logging
import time
import sys
import os
from collections import defaultdict, Counter
from typing import Dict, Any, List

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from category_builder import CategoryBuilder
from naive_bayes import NaiveBayesClassifier
from classification_evaluation import (
    train_test_split,
    evaluate as evaluate_model,
    save_report as save_eval_report
)

logger = logging.getLogger(__name__)


def setup_logging():
    """配置日志系统：同时输出到控制台和日志文件。

    控制台输出INFO级别，
    文件输出DEBUG级别。
    """
    log_dir = os.path.dirname(config.CLASSIFICATION_LOG_FILE)
    os.makedirs(log_dir, exist_ok=True)

    # 根logger
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # 清除已有handler，避免重复
    logger.handlers.clear()

    # 文件handler（DEBUG级别）
    file_handler = logging.FileHandler(
        config.CLASSIFICATION_LOG_FILE, mode='w', encoding='utf-8'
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


def load_json(filepath: str) -> Any:
    """加载JSON文件。

    Args:
        filepath: 文件路径

    Returns:
        解析后的数据

    Raises:
        FileNotFoundError: 文件不存在
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"文件不存在: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def build_category_profiles(
    category_labels: Dict[int, str],
    final_keywords_path: str,
    output_path: str,
    top_n: int = 50
) -> Dict[str, list]:
    """构建每个类别的关键词画像。

    使用final_keywords.json中该类别文档的Fusion关键词，
    按词频排序取TopN。

    Args:
        category_labels: 文档ID到类别的映射
        final_keywords_path: final_keywords.json路径
        output_path: 输出文件路径
        top_n: 每类保留的关键词数

    Returns:
        类别到关键词列表的映射字典
    """
    logger.info("构建类别关键词画像...")

    # 加载融合关键词
    final_keywords = load_json(final_keywords_path)

    # 按类别收集关键词
    category_word_scores: Dict[str, Dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for entry in final_keywords:
        doc_id = entry.get("doc_id")
        if doc_id is None:
            continue
        category = category_labels.get(doc_id)
        if category is None or category == "uncertain":
            continue

        for kw in entry.get("keywords", []):
            word = kw.get("word", "")
            score = kw.get("final_score", 0.0)
            if word:
                category_word_scores[category][word].append(score)

    # 对每个类别，按平均final_score排序取TopN
    profiles = {}
    for cat, word_scores in category_word_scores.items():
        avg_scores = {}
        for word, scores in word_scores.items():
            avg_scores[word] = round(sum(scores) / len(scores), 6)
        sorted_words = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
        profiles[cat] = [
            {"word": word, "avg_score": score}
            for word, score in sorted_words[:top_n]
        ]

    # 保存
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(profiles, f, ensure_ascii=False, indent=2)
    logger.info(f"类别关键词画像已保存: {output_path}")

    # 打印每个类别的Top5关键词
    for cat, keywords in profiles.items():
        top5 = [kw["word"] for kw in keywords[:5]]
        logger.info(f"  {cat}: {', '.join(top5)}")

    return profiles


def compute_category_statistics(
    tokens_list: list,
    category_labels: Dict[int, str],
    output_stats_path: str,
    output_dist_path: str
) -> None:
    """计算类别统计信息和分布。

    Args:
        tokens_list: 分词后的文档列表（含doc_id）
        category_labels: 文档ID到类别的映射
        output_stats_path: 统计信息输出路径
        output_dist_path: 分布数据输出路径
    """
    logger.info("计算类别统计信息...")

    # 按类别统计
    category_docs: Dict[str, list] = defaultdict(list)
    for doc in tokens_list:
        doc_id = doc.get("doc_id", 0)
        category = category_labels.get(doc_id)
        if category is None or category == "uncertain":
            continue
        category_docs[category].append(doc)

    total_labeled = sum(len(docs) for docs in category_docs.values())

    # 分布
    distribution = {}
    for cat, docs in sorted(category_docs.items()):
        distribution[cat] = len(docs)

    # 统计信息
    stats = {}
    for cat, docs in sorted(category_docs.items()):
        doc_lengths = [len(doc.get("tokens", [])) for doc in docs]
        avg_len = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0
        stats[cat] = {
            "document_count": len(docs),
            "percentage": round(len(docs) / total_labeled * 100, 2) if total_labeled > 0 else 0.0,
            "average_token_length": round(avg_len, 2),
            "min_token_length": min(doc_lengths) if doc_lengths else 0,
            "max_token_length": max(doc_lengths) if doc_lengths else 0
        }

    # 保存分布
    os.makedirs(os.path.dirname(output_dist_path), exist_ok=True)
    with open(output_dist_path, "w", encoding="utf-8") as f:
        json.dump(distribution, f, ensure_ascii=False, indent=2)
    logger.info(f"类别分布已保存: {output_dist_path}")

    # 保存统计信息
    os.makedirs(os.path.dirname(output_stats_path), exist_ok=True)
    with open(output_stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    logger.info(f"类别统计信息已保存: {output_stats_path}")

    # 打印统计概况
    logger.info("类别统计概况：")
    for cat, s in sorted(stats.items(), key=lambda x: x[1]["document_count"], reverse=True):
        logger.info(f"  {cat}: {s['document_count']}篇 ({s['percentage']:.1f}%), "
                    f"平均长度={s['average_token_length']:.1f}词")


def save_category_index(
    category_labels: Dict[int, str],
    output_path: str
) -> None:
    """保存类别文档索引（category→doc_id列表）。

    后续分类导航、聚类分析等模块可直接读取此文件。
    格式: {"attraction": [1, 2, 3, ...], "food": [8, 9, ...]}

    Args:
        category_labels: 文档ID到类别的映射
        output_path: 输出文件路径
    """
    index: Dict[str, list] = defaultdict(list)
    for doc_id, cat in category_labels.items():
        if cat != "uncertain":
            index[cat].append(doc_id)

    # 每类内按doc_id排序
    for cat in index:
        index[cat].sort()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dict(index), f, ensure_ascii=False, indent=2)

    total = sum(len(v) for v in index.values())
    logger.info(f"类别文档索引已保存: {output_path} ({total}篇, {len(index)}类)")


def save_document_categories(
    documents: list,
    predictions: list,
    output_path: str
) -> Dict[int, str]:
    """保存全量文档的分类结果。

    Args:
        documents: 文档列表（含doc_id, tokens）
        predictions: 预测结果列表（含category, probability, probabilities）
        output_path: 输出文件路径

    Returns:
        文档ID到类别的映射字典
    """
    logger.info("保存全量文档分类结果...")

    category_labels = {}
    output = {}
    for doc, pred in zip(documents, predictions):
        doc_id = doc.get("doc_id", 0)
        category = pred["category"]
        probability = pred["probability"]

        category_labels[doc_id] = category
        output[f"doc_{doc_id}"] = {
            "category": category,
            "probability": probability
        }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    logger.info(f"全量文档分类结果已保存: {output_path} ({len(output)}篇)")

    return category_labels


def main():
    """朴素贝叶斯文本分类系统主流程。"""
    # 记录开始时间
    start_time = time.time()

    # 设置日志
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("朴素贝叶斯文本分类系统启动")
    logger.info(f"类别: {config.CATEGORIES}")
    logger.info(f"Alpha: {config.NB_ALPHA}")
    logger.info(f"最大特征数: {config.NB_MAX_FEATURES}")
    logger.info(f"测试集比例: {config.NB_TEST_SIZE}")
    logger.info("=" * 60)

    try:
        # ==================== Step 1: 加载分词结果 ====================
        logger.info("[1/11] 加载分词结果...")
        with open(config.VITERBI_V2_PATH, "r", encoding="utf-8") as f:
            documents = json.load(f)
        logger.info(f"加载完成: {len(documents)}篇文档")

        # ==================== Step 2: 构建伪标签 ====================
        logger.info("[2/11] 构建弱监督伪标签...")
        builder = CategoryBuilder(config.VITERBI_V2_PATH)
        builder.documents = documents  # 复用已加载的数据
        pseudo_labels = builder.build_pseudo_labels()
        builder.save_pseudo_labels(config.PSEUDO_LABELS)

        # 获取有标签数据
        tokens_list, labels = builder.get_labeled_data()
        logger.info(f"有标签数据: {len(tokens_list)}篇")

        if len(tokens_list) == 0:
            logger.error("没有生成任何有效伪标签，无法继续训练")
            sys.exit(1)

        # ==================== Step 3: 划分训练/测试集 ====================
        logger.info("[3/11] 划分训练集和测试集...")
        X_train, y_train, X_test, y_test = train_test_split(
            tokens_list, labels,
            test_size=config.NB_TEST_SIZE,
            random_state=config.NB_RANDOM_STATE
        )

        # ==================== Step 4: 训练朴素贝叶斯模型 ====================
        logger.info("[4/11] 训练朴素贝叶斯模型...")
        nb_classifier = NaiveBayesClassifier(
            alpha=config.NB_ALPHA,
            max_features=config.NB_MAX_FEATURES
        )
        nb_classifier.fit(X_train, y_train)

        # 保存模型
        nb_classifier.save_model(config.NAIVE_BAYES_MODEL)
        nb_classifier.save_feature_vocabulary(config.FEATURE_VOCABULARY)

        # ==================== Step 5: 分类评测 ====================
        logger.info("[5/11] 分类评测...")
        report = evaluate_model(
            nb_classifier, X_test, y_test,
            classes=config.CATEGORIES,
            train_size=len(X_train),
            test_size=len(X_test)
        )
        save_eval_report(report, config.CLASSIFICATION_REPORT)

        # ==================== Step 6: 对全量文档预测 ====================
        logger.info("[6/11] 对全量文档预测...")
        all_tokens_list = [doc.get("tokens", []) for doc in documents]
        all_predictions = nb_classifier.predict_all_with_proba(all_tokens_list)
        category_labels = save_document_categories(
            documents, all_predictions, config.DOCUMENT_CATEGORIES
        )

        # ==================== Step 7: 统计类别分布 ====================
        logger.info("[7/11] 统计类别分布...")
        compute_category_statistics(
            documents, category_labels,
            config.CATEGORY_STATISTICS,
            config.CATEGORY_DISTRIBUTION
        )

        # ==================== Step 8: 生成类别文档索引 ====================
        logger.info("[8/11] 生成类别文档索引...")
        save_category_index(category_labels, config.CATEGORY_INDEX)

        # ==================== Step 9: 构建类别关键词画像 ====================
        logger.info("[9/11] 构建类别关键词画像...")
        build_category_profiles(
            category_labels,
            config.FINAL_KEYWORDS,
            config.CATEGORY_PROFILES,
            top_n=50
        )

        # ==================== Step 10: 生成模型特征分析 ====================
        logger.info("[10/11] 生成模型特征分析...")
        top_features = nb_classifier.get_top_features_per_class(top_n=20)
        feature_analysis = {
            "feature_count": len(nb_classifier.feature_vocabulary),
            "top_features_per_category": top_features
        }
        feature_analysis_path = os.path.join(
            config.OUTPUT_DIR, "feature_analysis.json"
        )
        with open(feature_analysis_path, "w", encoding="utf-8") as f:
            json.dump(feature_analysis, f, ensure_ascii=False, indent=2)
        logger.info(f"特征分析已保存: {feature_analysis_path}")

        # ==================== Step 11: 完成 ====================
        total_time = time.time() - start_time
        logger.info("=" * 60)
        logger.info("朴素贝叶斯文本分类完成！")
        logger.info(f"总耗时: {total_time:.2f}秒")
        logger.info(f"处理文档数: {len(documents)}")
        logger.info(f"有标签文档: {len(tokens_list)}")
        logger.info(f"模型精度: {report['accuracy']:.4f}")
        logger.info(f"Macro F1: {report['macro_f1']:.4f}")
        logger.info("=" * 60)
        logger.info("输出文件:")
        logger.info(f"  - 伪标签: {config.PSEUDO_LABELS}")
        logger.info(f"  - 模型参数: {config.NAIVE_BAYES_MODEL}")
        logger.info(f"  - 特征词表: {config.FEATURE_VOCABULARY}")
        logger.info(f"  - 全量分类: {config.DOCUMENT_CATEGORIES}")
        logger.info(f"  - 类别分布: {config.CATEGORY_DISTRIBUTION}")
        logger.info(f"  - 类别统计: {config.CATEGORY_STATISTICS}")
        logger.info(f"  - 类别索引: {config.CATEGORY_INDEX}")
        logger.info(f"  - 类别画像: {config.CATEGORY_PROFILES}")
        logger.info(f"  - 评测报告: {config.CLASSIFICATION_REPORT}")
        logger.info(f"  - 特征分析: {feature_analysis_path}")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"JSON解析错误: {e}")
        sys.exit(1)
    except ValueError as e:
        logger.error(f"数据错误: {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"运行出错: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
