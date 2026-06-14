# -*- coding: utf-8 -*-
"""
景区关键词画像模块 - 西安市旅游智能检索系统（第三阶段A）

为指定景区（如兵马俑、华清宫等），在其关联文档中统计
其他关键词的平均TF-IDF分数，生成景区关键词画像。

TODO [第五阶段·聚类完成后]:
当前画像基于共现文档统计TF-IDF平均分，问答数据中存在多景点
共现问题（如"兵马俑和华清宫一天能玩完吗？"），导致画像互相
污染（兵马俑画像中可能出现华清宫/回民街等无关词）。

优化方案（二选一）：
  方案A: PMI — 计算关键词与实体的点互信息
  方案B: P(keyword|entity) — 以实体为条件的条件概率
"""

import json
import logging
import os
from typing import List, Dict, Set, Any
from collections import defaultdict
from tqdm import tqdm

logger = logging.getLogger(__name__)


class EntityKeywordProfiler:
    """景区关键词画像生成器。

    对每个目标景区：
    1. 找出所有包含该景区名的文档
    2. 在这些文档的TF-IDF关键词中，统计其他词的平均分数
    3. 取TopK作为该景区的关联关键词画像

    Attributes:
        tfidf_keywords: TF-IDF关键词结果 [{doc_id, keywords}]
        tokenized_docs: 原始分词文档 [{doc_id, tokens}]
        entity_list: 目标景区列表
    """

    def __init__(self):
        """初始化景区关键词画像生成器。"""
        self.profiles = []

    def build_profiles(self, tfidf_keywords: List[Dict],
                       tokenized_docs: List[Dict],
                       entity_list: List[str],
                       top_k: int = 10) -> List[Dict]:
        """构建景区关键词画像。

        对每个景区：
        1. 遍历所有文档，找出tokens中包含该景区名的文档
        2. 在这些文档的TF-IDF结果中，统计所有其他词的平均TF-IDF分数
        3. 取TopK作为画像关键词

        Args:
            tfidf_keywords: TF-IDF关键词列表
            tokenized_docs: 原始分词文档列表
            entity_list: 目标景区名称列表
            top_k: 每个景区的画像关键词数

        Returns:
            景区画像列表：
            [{"entity": str, "keywords": [{"word": str, "score": float}, ...]}, ...]
        """
        logger.info(f"构建景区关键词画像, {len(entity_list)}个景区, TopK={top_k}...")

        # 构建 doc_id -> TF-IDF关键词的映射（快速查找）
        doc_tfidf_map = {}
        for entry in tfidf_keywords:
            doc_id = entry.get('doc_id')
            doc_tfidf_map[doc_id] = entry.get('keywords', [])

        # 构建 doc_id -> tokens的映射（快速查找）
        doc_tokens_map = {}
        for doc in tokenized_docs:
            doc_id = doc.get('doc_id')
            doc_tokens_map[doc_id] = doc.get('tokens', [])

        # 对每个景区构建画像
        profiles = []
        entity_set = set(entity_list)

        for entity in tqdm(entity_list, desc="构建景区画像"):
            # 找出包含该景区名的文档ID列表
            related_doc_ids = []
            for doc_id, tokens in doc_tokens_map.items():
                if entity in tokens:
                    related_doc_ids.append(doc_id)

            if not related_doc_ids:
                logger.warning(f"景区 '{entity}' 未在任何文档中出现，跳过")
                profiles.append({"entity": entity, "keywords": []})
                continue

            logger.debug(f"景区 '{entity}' 出现在 {len(related_doc_ids)} 篇文档中")

            # 在关联文档中，统计所有关键词的平均TF-IDF分数
            word_scores = defaultdict(float)
            word_count = defaultdict(int)

            for doc_id in related_doc_ids:
                keywords = doc_tfidf_map.get(doc_id, [])
                for kw in keywords:
                    word = kw['word']
                    score = kw['score']
                    # 排除景区名自身
                    if word == entity:
                        continue
                    word_scores[word] += score
                    word_count[word] += 1

            # 计算平均分
            avg_scores = {}
            for word, total_score in word_scores.items():
                avg_scores[word] = round(total_score / word_count[word], 6)

            # 排序取TopK
            sorted_words = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)
            top_keywords = [{"word": word, "score": score}
                            for word, score in sorted_words[:top_k]]

            profiles.append({"entity": entity, "keywords": top_keywords})

        self.profiles = profiles
        logger.info(f"景区关键词画像构建完成: {len(profiles)}个景区")
        return profiles

    def export_profiles(self, filepath: str) -> None:
        """将景区画像导出为JSON文件。

        Args:
            filepath: 输出文件路径
        """
        if not self.profiles:
            logger.warning("尚无画像数据，请先调用 build_profiles()")
            return

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.profiles, f, ensure_ascii=False, indent=2)
        file_size = os.path.getsize(filepath)
        logger.info(f"景区画像已导出: {filepath} ({file_size} bytes)")
