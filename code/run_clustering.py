# -*- coding: utf-8 -*-
"""
K-Means聚类与二次导航系统主入口 - 西安市旅游智能检索系统（第六阶段）

交互式CLI聚类演示，支持：
1. 用户输入查询词
2. 搜索召回相关文档
3. 自动K-Means聚类
4. 主题标签生成
5. 聚类质量评估
6. 保存5个输出文件
7. 循环查询

用法:
    python run_clustering.py
"""

import json
import logging
import os
import sys
import time
from typing import Dict, List, Any, Optional

import numpy as np

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from clustering import ClusterEngine
from cluster_navigation import ClusterNavigationBuilder

logger = logging.getLogger(__name__)


def setup_logging():
    """配置日志系统：同时输出到控制台和日志文件。

    控制台输出INFO级别，
    文件输出DEBUG级别。
    """
    log_dir = os.path.dirname(config.CLUSTER_LOG_FILE)
    os.makedirs(log_dir, exist_ok=True)

    # 根logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # 清除已有handler，避免重复
    root_logger.handlers.clear()

    # 文件handler（DEBUG级别）
    file_handler = logging.FileHandler(
        config.CLUSTER_LOG_FILE, mode='w', encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)

    # 控制台handler（INFO级别）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    return root_logger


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


def display_cluster_results(
    cluster_profiles: Dict[str, Dict[str, Any]],
    cluster_labels: Dict[int, int],
    doc_ids: List[int],
    engine: ClusterEngine,
    eval_scores: Optional[Dict[str, float]],
    total_docs: int,
    runtime: float
):
    """在CLI上显示聚类结果。

    Args:
        cluster_profiles: 聚类画像
        cluster_labels: 文档聚类映射
        doc_ids: 所有文档ID
        engine: ClusterEngine实例（用于获取摘要）
        eval_scores: 评估分数
        total_docs: 召回文档总数
        runtime: 聚类运行时间
    """
    n_clusters = len(cluster_profiles)
    print("=" * 40)
    print(f"共召回 {total_docs} 篇相关文档")
    print(f"聚成 {n_clusters} 类")
    print("=" * 40)

    # 按cluster_id排序显示
    for cluster_key in sorted(cluster_profiles.keys(),
                              key=lambda k: int(k.split("_")[1])):
        profile = cluster_profiles[cluster_key]
        cluster_id = profile["_cluster_id"]
        label = profile["label"]
        doc_count = profile["doc_count"]
        docs_in_cluster = profile["_doc_ids"]

        print(f"\n[{cluster_id + 1}] {label}（{doc_count}篇）")

        # 显示前CLUSTER_DISPLAY_DOCS篇文档
        display_limit = config.CLUSTER_DISPLAY_DOCS
        for doc_id in docs_in_cluster[:display_limit]:
            summary = engine.get_doc_summary(doc_id, config.CLUSTER_SUMMARY_LEN)
            print(f"   - doc_{doc_id}: {summary}")

        if len(docs_in_cluster) > display_limit:
            print(f"   ... 还有 {len(docs_in_cluster) - display_limit} 篇")

    # 评估分数
    print()
    print("=" * 40)
    if eval_scores:
        print(f"聚类质量: Silhouette={eval_scores.get('silhouette_score', 'N/A')}, "
              f"CH={eval_scores.get('calinski_harabasz_score', 'N/A')}, "
              f"DB={eval_scores.get('davies_bouldin_score', 'N/A')}")
    else:
        print("聚类质量: 样本不足，无法评估")
    print(f"聚类耗时: {runtime:.3f}秒")
    print("=" * 40)


def save_all_outputs(
    builder: ClusterNavigationBuilder,
    cluster_profiles: Dict[str, Dict[str, Any]],
    cluster_labels: Dict[int, int],
    doc_ids: List[int],
    nav_data: List[Dict[str, Any]],
    stats: Dict[str, Any],
    eval_scores: Optional[Dict[str, float]]
):
    """保存所有聚类输出文件。

    Args:
        builder: ClusterNavigationBuilder实例
        cluster_profiles: 聚类画像
        cluster_labels: 文档聚类映射
        doc_ids: 所有文档ID
        nav_data: 导航数据
        stats: 聚类统计
        eval_scores: 评估分数
    """
    # 1. document_clusters.json
    doc_clusters = builder.build_document_clusters(cluster_labels)
    builder.save_json(doc_clusters, "document_clusters.json")

    # 2. cluster_profiles.json (去除内部字段)
    profiles_output = {}
    for key, profile in cluster_profiles.items():
        profiles_output[key] = {
            "label": profile["label"],
            "keywords": profile["keywords"],
            "doc_count": profile["doc_count"]
        }
    builder.save_json(profiles_output, "cluster_profiles.json")

    # 3. cluster_navigation.json
    builder.save_json(nav_data, "cluster_navigation.json")

    # 4. cluster_statistics.json
    builder.save_json(stats, "cluster_statistics.json")

    # 5. cluster_evaluation.json
    evaluation = builder.build_cluster_evaluation(eval_scores)
    builder.save_json(evaluation, "cluster_evaluation.json")


def process_query(engine: ClusterEngine, builder: ClusterNavigationBuilder,
                  query: str) -> bool:
    """处理单次查询。

    Args:
        engine: ClusterEngine实例
        builder: ClusterNavigationBuilder实例
        query: 查询词

    Returns:
        处理是否成功
    """
    start_time = time.time()

    # 搜索
    doc_ids = engine.search_docs(query, top_n=config.CLUSTER_SEARCH_TOP_N)

    if len(doc_ids) < 2:
        print(f"\n查询「{query}」: 仅召回 {len(doc_ids)} 篇文档（至少需要2篇才能聚类）")
        print("结果太少，无法聚类")
        return False

    total_docs = len(doc_ids)
    logger.info(f"查询「{query}」: 召回 {total_docs} 篇文档")

    # 执行聚类
    try:
        cluster_labels = engine.cluster(doc_ids)
    except ValueError as e:
        print(f"\n聚类失败: {e}")
        return False

    # 生成标签
    cluster_profiles = engine.generate_cluster_labels(doc_ids, cluster_labels)

    # 获取向量和标签用于评估
    X, _ = engine.build_vectors(doc_ids)
    labels_array = np.array([cluster_labels[did] for did in doc_ids
                              if did in cluster_labels
                              and did in engine._doc_tokens_map
                              and len(engine._doc_tokens_map[did]) > 0])

    eval_scores = None
    if X.shape[0] >= 3 and len(set(labels_array)) >= 2:
        eval_scores = engine.evaluate(X, labels_array)

    runtime = time.time() - start_time

    # 构建导航数据
    nav_data = builder.build_navigation_data(
        cluster_profiles, cluster_labels, doc_ids
    )

    # 构建统计
    stats = builder.build_cluster_statistics(
        cluster_profiles, runtime, query=query, total_docs=total_docs
    )

    # 显示结果
    display_cluster_results(
        cluster_profiles, cluster_labels, doc_ids,
        engine, eval_scores, total_docs, runtime
    )

    # 保存所有输出
    save_all_outputs(
        builder, cluster_profiles, cluster_labels,
        doc_ids, nav_data, stats, eval_scores
    )

    # 打印保存的文件
    print("\n输出文件:")
    print(f"  - {config.DOCUMENT_CLUSTERS}")
    print(f"  - {config.CLUSTER_PROFILES}")
    print(f"  - {config.CLUSTER_NAVIGATION}")
    print(f"  - {config.CLUSTER_STATISTICS}")
    print(f"  - {config.CLUSTER_EVALUATION}")

    return True


def main():
    """K-Means聚类与二次导航系统主流程。

    交互式CLI，循环等待用户输入查询词。
    """
    # 设置日志
    setup_logging()
    root_logger = logging.getLogger()
    root_logger.info("=" * 60)
    root_logger.info("K-Means聚类与二次导航系统启动")
    root_logger.info(f"搜索Top-N: {config.CLUSTER_SEARCH_TOP_N}")
    root_logger.info(f"自动K值: {config.CLUSTER_K_AUTO}")
    root_logger.info(f"默认K值: {config.CLUSTER_DEFAULT_K}")
    root_logger.info("=" * 60)

    try:
        # 加载数据并初始化引擎
        print("正在加载数据...")
        logger.info("初始化聚类引擎...")

        engine = ClusterEngine(
            final_keywords_path=config.FINAL_KEYWORDS_PATH,
            viterbi_path=config.VITERBI_V2_PATH,
            cleaned_docs_path=config.CLEANED_DOCUMENTS_PATH
        )
        builder = ClusterNavigationBuilder(config.OUTPUT_DIR)

        logger.info(f"加载完成: {len(engine.final_keywords)}篇关键词, "
                    f"{len(engine.viterbi_tokens)}篇分词")
        print("数据加载完成！")
        print()

        # 交互式查询循环
        while True:
            try:
                query = input("请输入查询词（输入exit退出）: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if not query:
                continue

            if query.lower() == "exit":
                print("感谢使用！")
                break

            print()
            process_query(engine, builder, query)
            print()

        total_time = time.time() - 0  # placeholder for total
        logger.info("=" * 60)
        logger.info("K-Means聚类与二次导航系统结束")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        print(f"\n错误: 文件未找到 - {e}")
        print("请确保已完成前几个阶段的数据处理。")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error(f"JSON解析错误: {e}")
        print(f"\n错误: JSON解析失败 - {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"运行出错: {e}")
        print(f"\n错误: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
