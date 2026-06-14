# -*- coding: utf-8 -*-
"""
运行入口 - 西安旅游知识图谱构建

执行流程：
1. 依存句法解析：从问答数据中提取三元组
2. 实体字典构建：整合多源实体信息
3. 知识图谱构建：生成节点和边
4. 统计输出
"""

import sys
import os
import logging
import time

# 确保导入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from dependency_parser import DependencyParser
from knowledge_graph_builder import KnowledgeGraphBuilder


def setup_logging():
    """配置日志"""
    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_file = config.KG_LOG_FILE

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def step_dependency_parsing():
    """第一步：依存句法解析"""
    logger = logging.getLogger(__name__)
    logger.info("")
    logger.info("=" * 60)
    logger.info("第一步：依存句法解析")
    logger.info("=" * 60)

    parser = DependencyParser(config)
    parser.load_qa_data()
    parser.parse_all()
    parser.filter_low_frequency(min_support=config.KG_MIN_SUPPORT_DOCS)
    parser.save_json(config.KG_DEPENDENCY_CLEAN)

    return parser.extracted_triples


def step_knowledge_graph_building():
    """第二步：知识图谱构建"""
    logger = logging.getLogger(__name__)
    logger.info("")
    logger.info("=" * 60)
    logger.info("第二步：知识图谱构建")
    logger.info("=" * 60)

    builder = KnowledgeGraphBuilder(config)
    builder.load_all()
    builder.build_entity_dictionary()
    builder.save_entity_dictionary(config.KG_ENTITY_DICT)
    builder.build_graph()
    builder.deduplicate_edges()
    builder.save_graph(config.KG_GRAPH, config.KG_STATISTICS)

    return builder


def main():
    """主执行入口"""
    global logger
    logger = setup_logging()
    total_start = time.time()

    logger.info("=" * 60)
    logger.info("西安旅游知识图谱构建 - 启动")
    logger.info("=" * 60)

    # 第一步：依存解析
    t0 = time.time()
    triples = step_dependency_parsing()
    dep_time = time.time() - t0
    logger.info(f"依存解析完成: {len(triples)} 个三元组, 耗时 {dep_time:.2f} 秒")

    # 第二步：知识图谱构建
    t0 = time.time()
    builder = step_knowledge_graph_building()
    kg_time = time.time() - t0
    logger.info(f"图谱构建完成: {len(builder.nodes)} 节点, {len(builder.edges)} 边, 耗时 {kg_time:.2f} 秒")

    # 汇总
    total_time = time.time() - total_start
    logger.info("")
    logger.info("=" * 60)
    logger.info("构建完成！")
    logger.info(f"  总耗时: {total_time:.2f} 秒")
    logger.info(f"  依存三元组: {len(triples)}")
    logger.info(f"  实体数量: {len(builder.entity_dict)}")
    logger.info(f"  图谱节点: {len(builder.nodes)}")
    logger.info(f"  图谱边: {len(builder.edges)}")
    logger.info(f"  输出目录: {config.KG_OUTPUT_DIR}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
