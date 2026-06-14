# -*- coding: utf-8 -*-
"""关键词融合抽取模块 - 西安市旅游智能检索系统（第三阶段C）

提供TF-IDF与TextRank关键词的融合功能，包括：
1. 分数归一化（Min-Max）
2. 文档级加权融合
3. 全局融合排行榜
4. 景区画像融合
"""

import json
import logging
import math
import os
from typing import List, Dict, Any, Optional, Union
from collections import defaultdict
from tqdm import tqdm

logger = logging.getLogger(__name__)


class KeywordFusion:
    """关键词融合抽取器。

    融合TF-IDF和TextRank的关键词抽取结果，支持：
    - Min-Max分数归一化
    - 文档级加权融合（0.6 TF-IDF + 0.4 TextRank）
    - 全局融合排行
    - 景区画像融合

    Attributes:
        weight_tfidf: TF-IDF融合权重（默认0.6）
        weight_textrank: TextRank融合权重（默认0.4）
        top_k: 每篇文档保留的关键词数
    """

    def __init__(self, weight_tfidf: float = 0.6,
                 weight_textrank: float = 0.4,
                 top_k: int = 20):
        """初始化关键词融合器。

        Args:
            weight_tfidf: TF-IDF权重（默认0.6）
            weight_textrank: TextRank权重（默认0.4）
            top_k: 每篇文档保留的关键词数（默认20）

        Raises:
            ValueError: 如果权重之和不为1.0
        """
        if abs((weight_tfidf + weight_textrank) - 1.0) > 1e-6:
            raise ValueError(
                f"融合权重之和必须为1.0，当前为 {weight_tfidf + weight_textrank}"
            )

        self.weight_tfidf = weight_tfidf
        self.weight_textrank = weight_textrank
        self.top_k = top_k

        logger.info(
            f"KeywordFusion初始化完成: weight_tfidf={weight_tfidf}, "
            f"weight_textrank={weight_textrank}, top_k={top_k}"
        )

    def load_json(self, filepath: str) -> Any:
        """加载JSON文件。

        Args:
            filepath: JSON文件路径

        Returns:
            解析后的JSON数据

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式损坏
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"文件不存在: {filepath}")

        logger.info(f"加载文件: {filepath}")
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        logger.info(f"加载完成: {type(data).__name__}, 大小={len(data) if isinstance(data, (list, dict)) else 'N/A'}")
        return data

    def export_json(self, data: Any, filepath: str) -> None:
        """将数据导出为JSON文件。

        自动创建父目录。

        Args:
            data: 要导出的数据
            filepath: 输出文件路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        file_size = os.path.getsize(filepath)
        logger.info(f"已导出: {filepath} ({file_size} bytes)")

    def normalize_scores(self, keywords: List[Dict]) -> List[Dict]:
        """对关键词分数进行Min-Max归一化到[0,1]。

        对输入的keywords列表中的score字段进行归一化处理。
        如果所有分数相等（max==min），则所有归一化分数设为0.5。

        Args:
            keywords: 关键词列表，每项为 {"word": str, "score": float}

        Returns:
            归一化后的关键词列表，每项为 {"word": str, "score": float}
        """
        if not keywords:
            return []

        scores = [kw['score'] for kw in keywords]
        min_score = min(scores)
        max_score = max(scores)

        normalized = []
        for kw in keywords:
            if max_score == min_score:
                norm_score = 0.5
            else:
                norm_score = (kw['score'] - min_score) / (max_score - min_score)
            normalized.append({
                "word": kw['word'],
                "score": round(norm_score, 6)
            })

        return normalized

    def fuse_document(self, tfidf_kws: List[Dict],
                      textrank_kws: List[Dict]) -> List[Dict]:
        """融合单篇文档的TF-IDF和TextRank关键词。

        策略：
        1. 取TF-IDF TopK和TextRank TopK的并集
        2. 对每个词，如果只有TF-IDF分数则TextRank分数=0，反之亦然
        3. 融合公式: final_score = w_tfidf * normalized_tfidf + w_textrank * normalized_textrank
        4. 按final_score降序，取TopK

        Args:
            tfidf_kws: TF-IDF关键词列表（已归一化）
            textrank_kws: TextRank关键词列表（已归一化）

        Returns:
            融合后的关键词列表，每项含word、tfidf、textrank、final_score字段
        """
        # 构建词典
        word_data = {}

        for kw in tfidf_kws:
            word = kw['word']
            word_data[word] = {
                'tfidf': kw['score'],
                'textrank': 0.0
            }

        for kw in textrank_kws:
            word = kw['word']
            if word in word_data:
                word_data[word]['textrank'] = kw['score']
            else:
                word_data[word] = {
                    'tfidf': 0.0,
                    'textrank': kw['score']
                }

        # 计算融合分数
        fused = []
        for word, scores in word_data.items():
            final_score = (self.weight_tfidf * scores['tfidf'] +
                          self.weight_textrank * scores['textrank'])
            fused.append({
                "word": word,
                "tfidf": round(scores['tfidf'], 6),
                "textrank": round(scores['textrank'], 6),
                "final_score": round(final_score, 6)
            })

        # 按最终分数降序排列，取TopK
        fused.sort(key=lambda x: x['final_score'], reverse=True)
        return fused[:self.top_k]

    def fuse_all_documents(self, tfidf_results: List[Dict],
                           textrank_results: List[Dict]) -> List[Dict]:
        """批量融合所有文档的关键词。

        对tfidf_results和textrank_results按doc_id进行配对融合。
        两个列表必须长度相同且doc_id一一对应。

        Args:
            tfidf_results: TF-IDF结果列表（未归一化）
            textrank_results: TextRank结果列表（未归一化）

        Returns:
            融合后的结果列表，每项为 {"doc_id": int, "keywords": [...]}
        """
        if len(tfidf_results) != len(textrank_results):
            raise ValueError(
                f"TF-IDF结果数({len(tfidf_results)})与TextRank结果数"
                f"({len(textrank_results)})不一致"
            )

        logger.info(f"开始批量融合 {len(tfidf_results)} 篇文档...")
        fused_results = []

        for tfidf_entry, tr_entry in tqdm(
            zip(tfidf_results, textrank_results),
            total=len(tfidf_results),
            desc="融合文档关键词"
        ):
            doc_id = tfidf_entry['doc_id']

            # 验证doc_id一致
            if tr_entry['doc_id'] != doc_id:
                logger.warning(
                    f"文档ID不匹配: TF-IDF doc_id={doc_id}, "
                    f"TextRank doc_id={tr_entry['doc_id']}"
                )
                doc_id = tfidf_entry['doc_id']

            # 归一化
            normalized_tfidf = self.normalize_scores(tfidf_entry.get('keywords', []))
            normalized_textrank = self.normalize_scores(tr_entry.get('keywords', []))

            # 融合
            fused_keywords = self.fuse_document(normalized_tfidf, normalized_textrank)

            fused_results.append({
                "doc_id": doc_id,
                "keywords": fused_keywords
            })

        logger.info(f"批量融合完成: {len(fused_results)}篇文档")
        return fused_results

    def compute_global_fusion(self, fused_results: List[Dict],
                              top_n: int = 500,
                              min_doc_count: int = 5) -> List[Dict]:
        """计算全局融合关键词排行榜。

        使用加权公式排序：
            global_score = avg_fusion_score * log2(doc_count + 2)

        该公式同时兼顾融合分数和文档频率：
        - 高频好词（doc_count=1000, avg=0.5）→ 0.5 * log2(1002) ≈ 4.98
        - 低频满分词（doc_count=5, avg=1.0）→ 1.0 * log2(7) ≈ 2.81
        - 高频一般词（doc_count=500, avg=0.3）→ 0.3 * log2(502) ≈ 2.69

        过滤文档频率 < min_doc_count 的词，避免极端归一化噪声。

        Args:
            fused_results: 融合后的文档关键词结果
            top_n: 返回的关键词数量（默认500）
            min_doc_count: 最小文档频率（默认5），只考虑出现在>=N篇文档中的词

        Returns:
            全局融合排行榜，每项为 {"word": str, "score": float, "doc_count": int}
        """
        logger.info(f"计算全局融合排行榜, TopN={top_n}, min_doc_count={min_doc_count}...")

        word_scores = defaultdict(float)
        word_doc_count = defaultdict(int)

        for entry in tqdm(fused_results, desc="统计全局融合关键词"):
            for kw in entry.get('keywords', []):
                word = kw['word']
                word_scores[word] += kw['final_score']
                word_doc_count[word] += 1

        # 计算加权全局分数，并过滤低频词
        scored_words = []
        for word, total_score in word_scores.items():
            doc_count = word_doc_count[word]
            if doc_count < min_doc_count:
                continue
            avg_score = total_score / doc_count
            # 加权公式：avg_score * log2(doc_count + 2)
            # 兼顾融合质量和文档频率
            global_score = round(avg_score * math.log2(doc_count + 2), 6)
            scored_words.append((word, global_score, avg_score, doc_count))

        # 按加权全局分数降序排序
        scored_words.sort(key=lambda x: x[1], reverse=True)

        result = [
            {
                "word": word,
                "score": global_score,
                "avg_fusion_score": round(avg_score, 6),
                "doc_count": doc_count
            }
            for word, global_score, avg_score, doc_count in scored_words[:top_n]
        ]

        logger.info(
            f"全局融合排行榜生成完成: {len(result)}个词"
            f"（过滤前{len(word_scores)}个候选，"
            f"过滤掉{len(word_scores) - len(scored_words)}个低频词）"
        )
        return result

    def fuse_entity_profiles(self, tfidf_profiles: List[Dict],
                             textrank_profiles: List[Dict]) -> List[Dict]:
        """融合景区画像。

        对10个景区，分别融合TF-IDF画像和TextRank画像：
        1. 取两个画像的并集
        2. 使用同样权重融合（0.6/0.4）
        3. 排序取Top20

        Args:
            tfidf_profiles: TF-IDF景区画像列表
            textrank_profiles: TextRank景区画像列表

        Returns:
            融合后的景区画像列表
        """
        if len(tfidf_profiles) != len(textrank_profiles):
            raise ValueError(
                f"TF-IDF画像数({len(tfidf_profiles)})与TextRank画像数"
                f"({len(textrank_profiles)})不一致"
            )

        logger.info(f"开始融合景区画像, 共{len(tfidf_profiles)}个景区...")
        fused_profiles = []

        for tfidf_profile, tr_profile in tqdm(
            zip(tfidf_profiles, textrank_profiles),
            total=len(tfidf_profiles),
            desc="融合景区画像"
        ):
            entity = tfidf_profile['entity']

            # 验证entity一致
            if tr_profile['entity'] != entity:
                logger.warning(
                    f"景区名称不匹配: TF-IDF='{entity}', "
                    f"TextRank='{tr_profile['entity']}'"
                )
                entity = tfidf_profile['entity']

            # 归一化
            normalized_tfidf = self.normalize_scores(tfidf_profile.get('keywords', []))
            normalized_textrank = self.normalize_scores(tr_profile.get('keywords', []))

            # 融合（使用文档级融合策略）
            fused_keywords = self.fuse_document(normalized_tfidf, normalized_textrank)

            # 简化为score字段
            simplified_kws = [
                {"word": kw['word'], "score": kw['final_score']}
                for kw in fused_keywords
            ]

            fused_profiles.append({
                "entity": entity,
                "keywords": simplified_kws
            })

        logger.info(f"景区画像融合完成: {len(fused_profiles)}个景区")
        return fused_profiles
