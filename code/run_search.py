# -*- coding: utf-8 -*-
"""
主入口 - 西安市旅游检索系统检索与排序引擎
第四阶段B：检索与排序引擎

编排流程：
1. 加载配置和所有资源
2. 构建Champion List并保存
3. 运行交互式搜索（支持命令行输入）
4. 运行20个测试查询
5. 执行评测
6. 保存所有输出文件
"""

import json
import logging
import sys
import os
import time
from typing import Dict, Any

# 确保code目录在Python路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from search_engine import SearchEngine
from ranking import BM25Ranker
from search_evaluation import (
    run_evaluation, save_report, print_evaluation_summary, TEST_QUERIES
)


def setup_logging(log_path: str) -> logging.Logger:
    """配置日志系统

    Args:
        log_path: 日志文件路径

    Returns:
        配置好的 logger
    """
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # 清除已有handler避免重复
    if root_logger.handlers:
        root_logger.handlers.clear()

    # 控制台Handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)

    # 文件Handler
    file_handler = logging.FileHandler(log_path, 'w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    return root_logger


def save_search_results(results: Dict[str, Any], path: str) -> None:
    """保存搜索结果到JSON文件。

    Args:
        results: search()返回的结果字典
        path: 输出文件路径
    """
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"搜索结果已保存至: {path}")


def interactive_search(engine: SearchEngine) -> None:
    """交互式搜索循环。

    Args:
        engine: 初始化完成的SearchEngine实例
    """
    separator = "=" * 60
    print(f"\n{separator}")
    print("  西安旅游智能搜索引擎 v1.0")
    print(f"{separator}")
    print("  输入查询内容进行搜索，输入以下命令退出：")
    print("    'quit' / 'exit'     - 退出交互模式")
    print("    'help'              - 显示帮助信息")
    print("    'boolean:and 查询'  - AND布尔检索")
    print("    'boolean:or 查询'   - OR布尔检索")
    print(f"{separator}\n")

    while True:
        try:
            raw_input = input("输入查询: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n退出交互模式。")
            break

        if not raw_input:
            continue

        if raw_input.lower() in ('quit', 'exit'):
            print("退出交互模式。")
            break

        if raw_input.lower() == 'help':
            print(f"\n{separator}")
            print("  帮助信息")
            print(f"{separator}")
            print("  - 普通查询: 直接输入查询词")
            print("  - 布尔检索: boolean:and 词1 词2 -词3")
            print("  - 布尔检索: boolean:or 词1 词2")
            print(f"{separator}\n")
            continue

        # 检查是否为布尔检索
        if raw_input.startswith('boolean:'):
            parts = raw_input.split(maxsplit=1)
            if len(parts) == 2:
                mode = parts[0].replace('boolean:', '')
                bool_query = parts[1]
                try:
                    t0 = time.time()
                    bool_results = engine.boolean_search(bool_query, mode=mode)
                    elapsed = time.time() - t0
                    print(f"\n布尔检索 [{mode.upper()}] \"{bool_query}\"")
                    print(f"耗时: {elapsed * 1000:.1f}ms")
                    print(f"结果数: {len(bool_results)}")
                    if bool_results:
                        print(f"结果文档ID (Top-20): {bool_results[:20]}")
                    print()
                except ValueError as e:
                    print(f"错误: {e}\n")
                except Exception as e:
                    print(f"布尔检索失败: {e}\n")
            continue

        # 普通搜索
        try:
            t0 = time.time()
            search_result = engine.search(
                query=raw_input,
                top_k=config.SEARCH_TOP_K,
                use_champion=config.ENABLE_CHAMPION_LIST,
                expand_query=config.ENABLE_QUERY_EXPANSION
            )
            elapsed = time.time() - t0

            # 打印结果
            print(f"\n查询: \"{raw_input}\"")
            print(f"  分词: {search_result['processed_query']}")
            if search_result['expanded_terms'] and search_result['expanded_terms'] != search_result['processed_query']:
                print(f"  扩展: {search_result['expanded_terms']}")
            print(f"  候选: {search_result['stats']['total_candidates']} 篇文档")
            print(f"  评分: {search_result['stats']['total_scored']} 篇文档")
            print(f"  耗时: {elapsed * 1000:.1f}ms (召回 {search_result['stats']['retrieval_time'] * 1000:.1f}ms + "
                  f"排序 {search_result['stats']['ranking_time'] * 1000:.1f}ms)")
            print()

            if not search_result['results']:
                print("  未找到相关结果。\n")
                continue

            # 显示Top-10结果
            print(f"  Top-{min(10, len(search_result['results']))} 结果:")
            for i, r in enumerate(search_result['results'][:10], 1):
                print(f"  {i}. [{r['score']:.4f}] {r['title']}")
                print(f"     {r['snippet'][:80]}...")
                print()

        except Exception as e:
            print(f"搜索失败: {e}\n")
            logger.error(f"搜索出错", exc_info=True)


def main():
    """主入口函数"""
    start_time = time.time()

    # 配置日志
    logger = setup_logging(config.SEARCH_LOG_FILE)
    logger.info("=" * 60)
    logger.info("检索与排序引擎启动")
    logger.info("=" * 60)

    try:
        # 1. 初始化搜索引擎并加载资源
        logger.info("步骤 1/5: 初始化搜索引擎...")
        engine = SearchEngine(config)
        engine.load_resources()

        # 2. 构建或加载Champion List
        logger.info("步骤 2/5: 构建Champion List...")
        if config.ENABLE_CHAMPION_LIST:
            # 尝试加载已有Champion List
            champion_loaded = False
            try:
                with open(config.CHAMPION_LIST, 'r', encoding='utf-8') as f:
                    engine.champion_list = json.load(f)
                logger.info(f"Champion List已从文件加载: {len(engine.champion_list)} 个词项")
                champion_loaded = True
            except (FileNotFoundError, json.JSONDecodeError):
                logger.info("未找到已有Champion List文件，开始构建...")

            if not champion_loaded:
                engine.build_champion_list(top_n=config.CHAMPION_TOP_N)
                # 保存
                with open(config.CHAMPION_LIST, 'w', encoding='utf-8') as f:
                    json.dump(engine.champion_list, f, ensure_ascii=False, indent=2)
                logger.info(f"Champion List已保存至: {config.CHAMPION_LIST}")

        # 3. 运行测试查询
        logger.info("步骤 3/5: 运行测试查询...")
        test_results = []
        for query in TEST_QUERIES:
            result = engine.search(
                query=query,
                top_k=config.SEARCH_TOP_K,
                use_champion=config.ENABLE_CHAMPION_LIST,
                expand_query=config.ENABLE_QUERY_EXPANSION
            )
            test_results.append(result)

        # 保存测试结果
        with open(config.SEARCH_TEST_RESULTS, 'w', encoding='utf-8') as f:
            json.dump(test_results, f, ensure_ascii=False, indent=2)
        logger.info(f"测试结果已保存至: {config.SEARCH_TEST_RESULTS}")

        # 4. 执行评测
        logger.info("步骤 4/5: 执行检索评测...")
        evaluation_results = run_evaluation(engine, TEST_QUERIES, config.SEARCH_TOP_K)
        report = save_report(evaluation_results, config.SEARCH_EVALUATION)
        print_evaluation_summary(report)

        # 5. 交互式搜索
        logger.info("步骤 5/5: 启动交互式搜索...")
        interactive_search(engine)

        # 打印最终摘要
        elapsed = time.time() - start_time
        logger.info("=" * 60)
        logger.info("检索与排序引擎运行完成")
        logger.info(f"总耗时: {elapsed:.2f} 秒")
        logger.info("=" * 60)

    except FileNotFoundError as e:
        logger.error("文件未找到: %s", e)
        print(f"\n错误：文件未找到 - {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("JSON解析失败: %s", e)
        print(f"\n错误：JSON解析失败 - {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        logger.error("数据格式错误: %s", e)
        print(f"\n错误：数据格式错误 - {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        print("\n操作被用户中断", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        logger.error("未知错误: %s", e, exc_info=True)
        print(f"\n未知错误：{e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
