# -*- coding: utf-8 -*-
"""
主入口 - 西安市旅游检索系统倒排索引构建
第四阶段A：基础倒排索引构建

编排流程：
1. 加载配置和分词文档
2. 构建倒排索引
3. 统计文档长度
4. 保存所有输出文件
5. 生成索引统计信息
6. 打印最终摘要
"""

import json
import logging
import sys
import os
import time
from typing import Dict, Any

from tqdm import tqdm

# 确保code目录在Python路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from inverted_index import InvertedIndexBuilder
from index_statistics import IndexStatistics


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


def print_summary(stats: Dict[str, Any], elapsed: float) -> None:
    """打印索引构建摘要

    Args:
        stats: 索引统计字典
        elapsed: 耗时（秒）
    """
    separator = "=" * 60
    print(f"\n{separator}")
    print("  倒排索引构建完成！")
    print(f"{separator}")
    print(f"  ⏱  总耗时         : {elapsed:.2f} 秒")
    print(f"  📄 文档总数        : {stats['total_documents']:,}")
    print(f"  🔤 词项数          : {stats['vocabulary_size']:,}")
    print(f"  📝 总词次数        : {stats['total_token_count']:,}")
    print(f"  📏 平均文档长度    : {stats['average_doc_length']:.1f}")
    print(f"  📏 最大文档长度    : {stats['max_doc_length']:,}")
    print(f"  📏 最小文档长度    : {stats['min_doc_length']:,}")
    if stats['filters_applied']:
        print(f"  🔧 过滤规则        : {', '.join(stats['filters_applied'])}")
    print(f"{separator}\n")


def main():
    """主入口函数"""
    start_time = time.time()

    # 配置日志
    logger = setup_logging(config.INDEX_LOG_FILE)
    logger.info("=" * 60)
    logger.info("倒排索引构建系统启动")
    logger.info("=" * 60)

    try:
        # 1. 初始化索引构建器
        logger.info("步骤 1/5: 初始化索引构建器...")
        builder = InvertedIndexBuilder(config)

        # 2. 加载分词文档
        logger.info("步骤 2/5: 加载分词文档...")
        logger.info("输入文件: %s", config.TOKENIZED_DOCUMENTS)
        tokens_list, doc_ids = builder.load_documents(config.TOKENIZED_DOCUMENTS)
        logger.info("已加载 %d 篇文档", len(doc_ids))

        # 3. 构建倒排索引
        logger.info("步骤 3/5: 构建倒排索引...")
        builder.build_index(tokens_list, doc_ids)

        # 4. 统计文档长度
        logger.info("步骤 4/5: 统计文档长度...")
        builder.compute_document_lengths(tokens_list, doc_ids)

        # 5. 保存所有输出文件并生成统计信息
        logger.info("步骤 5/5: 保存索引文件...")
        builder.save_index(
            config.INVERTED_INDEX,
            config.TERM_DICTIONARY,
            config.DOCUMENT_LENGTH
        )

        # 生成并保存统计信息
        stats_calculator = IndexStatistics()
        stats = stats_calculator.compute(
            builder.inverted_index,
            builder.document_lengths,
            len(doc_ids)
        )
        stats_calculator.save(config.INDEX_STATISTICS)

        # 打印摘要
        elapsed = time.time() - start_time
        print_summary(stats, elapsed)
        logger.info("所有输出文件已保存到: %s", config.OUTPUT_DIR)
        logger.info("总耗时: %.2f 秒", elapsed)

    except FileNotFoundError as e:
        logger.error("文件未找到: %s", e)
        print(f"\n❌ 错误：文件未找到 - {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        logger.error("JSON解析失败: %s", e)
        print(f"\n❌ 错误：JSON解析失败 - {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        logger.error("数据格式错误: %s", e)
        print(f"\n❌ 错误：数据格式错误 - {e}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.warning("用户中断操作")
        print("\n⚠️  操作被用户中断", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        logger.error("未知错误: %s", e, exc_info=True)
        print(f"\n❌ 未知错误：{e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
