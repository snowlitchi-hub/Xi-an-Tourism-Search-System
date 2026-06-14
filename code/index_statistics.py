# -*- coding: utf-8 -*-
"""
索引统计模块 - 西安市旅游智能检索系统
第四阶段A：基础倒排索引构建

提供 IndexStatistics 类，负责：
1. 计算索引的统计指标
2. 保存统计结果到JSON
"""

import json
import os
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)


class IndexStatistics:
    """索引统计计算器

    根据倒排索引、文档长度等数据，计算索引相关统计指标。
    """

    def __init__(self):
        """初始化统计计算器"""
        self.stats: Dict[str, Any] = {}

    def compute(
        self,
        inverted_index: Dict[str, List[Dict]],
        document_lengths: Dict[str, int],
        total_docs: int
    ) -> Dict[str, Any]:
        """计算索引统计指标

        Args:
            inverted_index: 倒排索引 {term: [{doc_id, tf}, ...]}
            document_lengths: 文档长度 {doc_id_str: length}
            total_docs: 文档总数

        Returns:
            包含以下字段的统计字典:
            - total_documents: 文档总数
            - vocabulary_size: 词项数（词典大小）
            - total_index_entries: 索引条目数（= vocabulary_size）
            - total_token_count: 总词次数（所有tf_total之和）
            - average_doc_length: 平均文档长度
            - max_doc_length: 最大文档长度
            - min_doc_length: 最小文档长度
            - min_df_filter: 最小文档频率过滤阈值
            - filters_applied: 已应用的过滤规则列表
        """
        if not inverted_index:
            self.stats = {
                "total_documents": total_docs,
                "vocabulary_size": 0,
                "total_index_entries": 0,
                "total_token_count": 0,
                "average_doc_length": 0.0,
                "max_doc_length": 0,
                "min_doc_length": 0,
                "min_df_filter": 1,
                "filters_applied": []
            }
            return self.stats

        vocab_size = len(inverted_index)
        total_entries = vocab_size  # 每个词项一个条目

        # 统计总词次数：遍历每个词的倒排列表，累加tf
        total_token_count = 0
        for posting_list in inverted_index.values():
            for entry in posting_list:
                total_token_count += entry["tf"]

        # 文档长度统计
        doc_length_values = list(document_lengths.values())
        if doc_length_values:
            max_len = max(doc_length_values)
            min_len = min(doc_length_values)
            avg_len = sum(doc_length_values) / len(doc_length_values)
        else:
            max_len = 0
            min_len = 0
            avg_len = 0.0

        self.stats = {
            "total_documents": total_docs,
            "vocabulary_size": vocab_size,
            "total_index_entries": total_entries,
            "total_token_count": total_token_count,
            "average_doc_length": round(avg_len, 1),
            "max_doc_length": max_len,
            "min_doc_length": min_len,
            "min_df_filter": 1,
            "filters_applied": []
        }

        logger.info("索引统计计算完成")
        return self.stats

    def save(self, path: str) -> None:
        """保存统计结果到JSON文件

        Args:
            path: 输出文件路径
        """
        if not self.stats:
            logger.warning("统计结果为空，跳过保存")
            return

        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.stats, f, ensure_ascii=False, indent=2)

        file_size = os.path.getsize(path)
        logger.info("索引统计已保存: %s (%.1f KB)", path, file_size / 1024)
