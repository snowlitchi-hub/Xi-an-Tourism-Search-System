# -*- coding: utf-8 -*-
"""
检索评测模块 - 西安市旅游检索系统
第四阶段B：检索与排序引擎

提供测试查询评测功能，评测指标包括平均查询时间、平均召回数等。
"""

import time
import json
import logging
from typing import Dict, List, Any
from statistics import mean

logger = logging.getLogger(__name__)

# 20个标准测试查询
TEST_QUERIES = [
    "兵马俑攻略", "大雁塔夜景", "华山一日游", "回民街美食",
    "华清池门票", "钟楼住宿", "大唐不夜城", "陕西历史博物馆",
    "西安城墙", "长恨歌演出", "兵马俑门票", "鼓楼附近",
    "大明宫遗址公园", "西安美食", "西安三日游", "秦始皇陵",
    "碑林博物馆", "音乐喷泉", "大唐芙蓉园", "青龙寺樱花"
]


def run_evaluation(search_engine, test_queries: List[str] = None,
                   top_k: int = 20) -> List[Dict[str, Any]]:
    """对测试查询执行检索评测。

    对每个测试查询执行搜索，统计：
    - 查询时间和排序时间
    - 候选文档数和评分数
    - 结果中top_k的BM25得分
    - 关键词覆盖情况

    Args:
        search_engine: SearchEngine实例（已加载资源）
        test_queries: 测试查询列表，默认使用 TEST_QUERIES
        top_k: 每个查询返回的结果数

    Returns:
        每个测试查询的评测结果列表
    """
    if test_queries is None:
        test_queries = TEST_QUERIES

    logger.info("=" * 60)
    logger.info(f"开始检索评测: {len(test_queries)} 个测试查询")
    logger.info("=" * 60)

    results = []

    for i, query in enumerate(test_queries):
        logger.info(f"[{i + 1}/{len(test_queries)}] 查询: \"{query}\"")

        t_start = time.time()

        # 执行搜索
        search_result = search_engine.search(
            query=query,
            top_k=top_k,
            use_champion=search_engine.config.ENABLE_CHAMPION_LIST,
            expand_query=search_engine.config.ENABLE_QUERY_EXPANSION
        )

        total_time = time.time() - t_start

        # 提取结果
        doc_ids = [r['doc_id'] for r in search_result['results']]
        scores = [r['score'] for r in search_result['results']]
        titles = [r['title'] for r in search_result['results']]

        # 统计信息
        query_eval = {
            'query': query,
            'processed_query': search_result['processed_query'],
            'expanded_terms': search_result['expanded_terms'],
            'num_results': len(search_result['results']),
            'num_candidates': search_result['stats']['total_candidates'],
            'num_scored': search_result['stats']['total_scored'],
            'retrieval_time_ms': round(search_result['stats']['retrieval_time'] * 1000, 2),
            'ranking_time_ms': round(search_result['stats']['ranking_time'] * 1000, 2),
            'total_time_ms': round(total_time * 1000, 2),
            'avg_bm25_score': round(mean(scores), 4) if scores else 0.0,
            'max_bm25_score': round(max(scores), 4) if scores else 0.0,
            'min_bm25_score': round(min(scores), 4) if scores else 0.0,
            'unique_doc_count': len(set(doc_ids)),
            'results': [
                {
                    'doc_id': r['doc_id'],
                    'score': r['score'],
                    'title': r['title'],
                    'snippet': r['snippet']
                }
                for r in search_result['results']
            ]
        }

        results.append(query_eval)

        # 日志输出简要信息
        logger.info(
            f"  → {len(search_result['results'])} 结果 | "
            f"候选 {search_result['stats']['total_candidates']} | "
            f"耗时 {total_time * 1000:.0f}ms | "
            f"平均分 {query_eval['avg_bm25_score']:.3f}"
        )

    return results


def compute_aggregate_metrics(evaluation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """计算聚合评测指标。

    Args:
        evaluation_results: run_evaluation的返回结果

    Returns:
        聚合指标字典
    """
    if not evaluation_results:
        return {}

    num_queries = len(evaluation_results)

    # 提取各指标
    total_times = [r['total_time_ms'] for r in evaluation_results]
    retrieval_times = [r['retrieval_time_ms'] for r in evaluation_results]
    ranking_times = [r['ranking_time_ms'] for r in evaluation_results]
    num_results_list = [r['num_results'] for r in evaluation_results]
    num_candidates_list = [r['num_candidates'] for r in evaluation_results]
    num_scored_list = [r['num_scored'] for r in evaluation_results]
    avg_scores = [r['avg_bm25_score'] for r in evaluation_results]

    # 计算聚合指标
    metrics = {
        'total_queries': num_queries,
        'avg_total_time_ms': round(mean(total_times), 2),
        'avg_retrieval_time_ms': round(mean(retrieval_times), 2),
        'avg_ranking_time_ms': round(mean(ranking_times), 2),
        'avg_num_results': round(mean(num_results_list), 2),
        'avg_num_candidates': round(mean(num_candidates_list), 1),
        'avg_num_scored': round(mean(num_scored_list), 1),
        'avg_bm25_score': round(mean(avg_scores), 4),
        'total_time_all_queries_ms': round(sum(total_times), 2),
        'max_retrieval_time_ms': max(retrieval_times),
        'min_retrieval_time_ms': min(retrieval_times),
        'max_ranking_time_ms': max(ranking_times),
        'min_ranking_time_ms': min(ranking_times),
        'zero_result_queries': sum(1 for r in evaluation_results if r['num_results'] == 0),
    }

    # 按查询时间排序的耗时查询
    sorted_by_time = sorted(evaluation_results, key=lambda x: -x['total_time_ms'])
    metrics['slowest_queries'] = [
        {'query': r['query'], 'time_ms': r['total_time_ms']}
        for r in sorted_by_time[:5]
    ]

    return metrics


def save_report(evaluation_results: List[Dict[str, Any]],
                report_path: str) -> None:
    """保存评测报告到JSON文件。

    Args:
        evaluation_results: run_evaluation的返回结果
        report_path: 输出文件路径
    """
    metrics = compute_aggregate_metrics(evaluation_results)

    report = {
        'evaluation_config': {
            'num_queries': len(evaluation_results),
            'top_k': len(evaluation_results[0]['results']) if evaluation_results else 0,
        },
        'aggregate_metrics': metrics,
        'per_query_results': evaluation_results
    }

    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info(f"评测报告已保存至: {report_path}")
    return report


def print_evaluation_summary(report: Dict[str, Any]) -> None:
    """打印评测摘要到控制台。

    Args:
        report: save_report生成的报告字典
    """
    metrics = report.get('aggregate_metrics', {})
    separator = "=" * 60

    print(f"\n{separator}")
    print(f"  检索评测报告")
    print(f"{separator}")
    print(f"  [*] 测试查询        : {metrics.get('total_queries', 0)}")
    print(f"  [-] 平均总耗时      : {metrics.get('avg_total_time_ms', 0):.2f} ms")
    print(f"  [-] 平均召回耗时    : {metrics.get('avg_retrieval_time_ms', 0):.2f} ms")
    print(f"  [-] 平均排序耗时    : {metrics.get('avg_ranking_time_ms', 0):.2f} ms")
    print(f"  [-] 平均候选文档数  : {metrics.get('avg_num_candidates', 0):.1f}")
    print(f"  [-] 平均评分数      : {metrics.get('avg_num_scored', 0):.1f}")
    print(f"  [-] 平均BM25得分    : {metrics.get('avg_bm25_score', 0):.4f}")
    print(f"  [-] 零结果查询数    : {metrics.get('zero_result_queries', 0)}")
    print(f"{separator}")

    slowest = metrics.get('slowest_queries', [])
    if slowest:
        print(f"  最慢查询 (Top-5):")
        for i, q in enumerate(slowest, 1):
            print(f"    {i}. \"{q['query']}\" - {q['time_ms']:.2f}ms")
    print(f"{separator}\n")
