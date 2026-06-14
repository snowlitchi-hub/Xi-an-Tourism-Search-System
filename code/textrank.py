# -*- coding: utf-8 -*-
"""
TextRank关键词抽取模块 - 西安市旅游智能检索系统（第三阶段B）

基于TextRank算法的关键词抽取系统：
1. 文本预处理与过滤
2. 共现窗口词语图构建
3. TextRank迭代计算（纯Python实现，无networkx依赖）
4. 关键词提取（支持与TF-IDF融合增强）
5. 全局关键词排行榜
6. 景区关键词画像

References:
    Mihalcea & Tarau (2004). TextRank: Bringing Order into Text.
"""

import json
import logging
import math
import os
import re
from collections import defaultdict, Counter
from typing import List, Dict, Set, Tuple, Any, Optional
from tqdm import tqdm

logger = logging.getLogger(__name__)

# 纯数字正则
DIGIT_PATTERN = re.compile(r'^[0-9]+(?:\.[0-9]+)?$')


def is_chinese_char(c: str) -> bool:
    """判断字符是否为CJK统一表意文字（中文字符）。

    Args:
        c: 单个字符

    Returns:
        True如果该字符是中文字符
    """
    return '\u4e00' <= c <= '\u9fff'


def is_pure_punctuation(token: str) -> bool:
    """判断token是否全为标点符号（无中文、无英文、无数字）。

    Args:
        token: 待判断的词

    Returns:
        True如果token中不包含任何中文字符、英文字母或数字
    """
    if not token:
        return True
    for c in token:
        if is_chinese_char(c) or c.isalpha() or c.isdigit():
            return False
    return True


class TextRankExtractor:
    """TextRank关键词抽取器。

    提供完整的TextRank关键词抽取流水线：
    1. 文本预处理（过滤停用词/单字词/数字/标点）
    2. 构建共现词语图
    3. TextRank迭代计算
    4. 关键词提取（支持TF-IDF融合）
    5. 全局关键词排行
    6. 景区关键词画像

    Attributes:
        stopwords: 停用词集合
        domain_words: 领域词典集合
        window_size: 共现窗口大小
        window_step: 窗口滑动步长
        damping: 阻尼系数d
        max_iter: 最大迭代次数
        convergence: 收敛阈值
        min_freq: 低频词过滤阈值
        fusion_weight_tr: TextRank融合权重（TF-IDF权重=1-此值）
    """

    def __init__(self, stopwords: Set[str], domain_words: Set[str],
                 config: Any = None):
        """初始化TextRank抽取器。

        Args:
            stopwords: 停用词集合
            domain_words: 领域词典集合
            config: 配置模块（需包含TEXTRANK_*系列配置项）
        """
        self.stopwords = stopwords
        self.domain_words = domain_words

        # 从config读取配置，有默认值兜底
        self.window_size = getattr(config, 'TEXTRANK_WINDOW_SIZE', 4)
        self.window_step = getattr(config, 'TEXTRANK_WINDOW_STEP', 1)
        self.damping = getattr(config, 'TEXTRANK_DAMPING', 0.85)
        self.max_iter = getattr(config, 'TEXTRANK_MAX_ITER', 50)
        self.convergence = getattr(config, 'TEXTRANK_CONVERGENCE', 1e-4)
        self.min_freq = getattr(config, 'TEXTRANK_MIN_FREQ', 3)
        self.fuse_tfidf = getattr(config, 'TEXTRANK_FUSE_TFIDF', True)
        self.fusion_weight_tr = getattr(config, 'TEXTRANK_FUSION_WEIGHT_TR', 0.7)

        # 缓存：低频词过滤用的词频统计（跨文档）
        self._global_word_freq: Counter = Counter()

        logger.info(
            f"TextRankExtractor初始化: "
            f"window={self.window_size}, step={self.window_step}, "
            f"damping={self.damping}, "
            f"max_iter={self.max_iter}, conv={self.convergence}, "
            f"min_freq={self.min_freq}, fuse_tfidf={self.fuse_tfidf}, "
            f"fusion_weight_tr={self.fusion_weight_tr}"
        )

    # ==================== 模块1：文本预处理与过滤 ====================

    def preprocess(self, tokens: List[str]) -> List[str]:
        """过滤停用词/单字词/数字/标点，返回干净候选词列表。

        过滤规则（按顺序）：
        1. 去除空字符串和空白字符
        2. 去除纯标点符号token
        3. 去除纯数字token
        4. 去除停用词
        5. 去除单字词（除非在增强词典中）

        Args:
            tokens: 分词结果列表

        Returns:
            过滤后的候选词列表
        """
        cleaned = []
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            # 过滤纯标点
            if is_pure_punctuation(token):
                continue
            # 过滤纯数字
            if DIGIT_PATTERN.match(token):
                continue
            # 过滤停用词
            if token in self.stopwords:
                continue
            # 单字词：仅当在领域词典中才保留
            if len(token) == 1:
                if token in self.domain_words:
                    cleaned.append(token)
                continue
            # 正常词保留
            cleaned.append(token)

        return cleaned

    def _build_global_freq(self, all_cleaned_tokens: List[List[str]]) -> None:
        """构建全局词频统计，用于低频词过滤。

        Args:
            all_cleaned_tokens: 所有文档预处理后的token列表
        """
        for tokens in all_cleaned_tokens:
            self._global_word_freq.update(set(tokens))

    def _filter_low_freq(self, tokens: List[str]) -> List[str]:
        """过滤低频词（出现次数 < min_freq的词）。

        Args:
            tokens: 候选词列表

        Returns:
            过滤低频词后的列表
        """
        if not self._global_word_freq:
            return tokens
        return [t for t in tokens if self._global_word_freq.get(t, 0) >= self.min_freq]

    # ==================== 模块2：构建词语图 ====================

    def build_word_graph(self, tokens: List[str],
                         window_size: int = None,
                         window_step: int = None) -> Dict[str, Dict[str, float]]:
        """构建共现词语图（无向加权图）。

        使用滑动窗口法：窗口内所有词两两建立无向边，边权为共现计数累加。

        Args:
            tokens: 预处理后的候选词列表
            window_size: 滑动窗口大小，默认使用self.window_size
            window_step: 窗口滑动步长，默认使用self.window_step。
                         step=1: 每个位置都建窗口（密集图）
                         step=2: 隔1个词建一次窗口（稀疏图，长文本更高效）

        Returns:
            词语图字典 {node: {neighbor: weight}}
        """
        if window_size is None:
            window_size = self.window_size
        if window_step is None:
            window_step = self.window_step

        graph: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

        n = len(tokens)
        if n < 2:
            return dict(graph)

        for i in range(0, n, window_step):
            # 当前词与窗口内后续词两两建立边
            end = min(i + window_size, n)
            for j in range(i + 1, end):
                w1 = tokens[i]
                w2 = tokens[j]
                if w1 == w2:
                    continue
                # 无向图：双向累加
                graph[w1][w2] += 1.0
                graph[w2][w1] += 1.0

        # 转为普通dict
        return {node: dict(neighbors) for node, neighbors in graph.items()}

    # ==================== 模块3：TextRank迭代计算 ====================

    def textrank_iteration(self, graph: Dict[str, Dict[str, float]],
                           damping: float = None, max_iter: int = None,
                           conv: float = None) -> Tuple[Dict[str, float], int, bool]:
        """TextRank迭代计算节点得分。

        迭代公式：
            S(Vi) = (1-d) + d * Σ(Vj∈In(Vi)) (wji / Σ(Vk∈Out(Vj)) wjk) * S(Vj)

        其中In(Vi)为指向Vi的节点集合（无向图中即邻居节点）。

        Args:
            graph: 词语图 {node: {neighbor: weight}}
            damping: 阻尼系数d，默认使用self.damping
            max_iter: 最大迭代次数，默认使用self.max_iter
            conv: 收敛阈值，默认使用self.convergence

        Returns:
            (节点得分字典, 实际迭代次数, 是否收敛)的元组
        """
        if damping is None:
            damping = self.damping
        if max_iter is None:
            max_iter = self.max_iter
        if conv is None:
            conv = self.convergence

        nodes = list(graph.keys())
        n_nodes = len(nodes)

        if n_nodes == 0:
            return {}, 0, False

        if n_nodes == 1:
            return {nodes[0]: 1.0}, 0, True

        # 预计算每个节点的出边权重和
        # 无向图中，In(Vj) = Out(Vj) = 所有邻居
        out_sum: Dict[str, float] = {}
        for node, neighbors in graph.items():
            out_sum[node] = sum(neighbors.values())

        # 初始化所有节点分数为1.0
        scores: Dict[str, float] = {node: 1.0 for node in nodes}

        # 迭代计算
        final_iter = 0
        converged = False
        for iteration in range(max_iter):
            final_iter = iteration + 1
            prev_scores = scores.copy()
            max_diff = 0.0

            for node in nodes:
                neighbors = graph[node]
                # 计算所有邻居的加权贡献
                weighted_sum = 0.0
                for neighbor, weight in neighbors.items():
                    # wji / Σ wjk
                    if out_sum[neighbor] > 0:
                        weighted_sum += (weight / out_sum[neighbor]) * prev_scores[neighbor]

                # S(Vi) = (1-d) + d * Σ(...)
                scores[node] = (1.0 - damping) + damping * weighted_sum

                # 更新最大变化量
                diff = abs(scores[node] - prev_scores[node])
                if diff > max_diff:
                    max_diff = diff

            # 检查收敛
            if max_diff < conv:
                converged = True
                logger.debug(f"TextRank收敛于迭代次数: {final_iter}, max_diff={max_diff:.6e}")
                break

        logger.debug(f"TextRank迭代完成: {n_nodes}个节点, {final_iter}次迭代, 收敛={converged}")

        return scores, final_iter, converged

    # ==================== 模块4：关键词提取 ====================

    def extract_keywords(self, tokens: List[str], top_k: int = 20,
                         tfidf_keywords: List[Dict] = None) -> List[Dict]:
        """从单篇文档的分词结果中提取TextRank关键词。

        流程：
        1. 预处理过滤
        2. 构建共现图
        3. TextRank迭代
        4. 排序取TopK
        5. 可选TF-IDF融合增强

        Args:
            tokens: 原始分词结果列表
            top_k: 提取的关键词数量
            tfidf_keywords: 该文档的TF-IDF关键词列表（用于融合增强）
                            [{"word": str, "score": float}, ...]

        Returns:
            关键词列表 [{"word": str, "score": float}, ...]
        """
        # 1. 预处理
        cleaned = self.preprocess(tokens)

        # 2. 低频词过滤
        cleaned = self._filter_low_freq(cleaned)

        if not cleaned:
            return []

        # 3. 构建共现图
        graph = self.build_word_graph(cleaned)

        if not graph:
            return []

        # 4. TextRank迭代
        scores, n_iter, converged = self.textrank_iteration(graph)

        if not scores:
            return []

        # 5. 排序取TopK
        sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        textrank_results = [{"word": word, "score": round(score, 6)}
                            for word, score in sorted_words[:top_k]]

        # 6. 可选TF-IDF融合增强
        if self.fuse_tfidf and tfidf_keywords:
            textrank_results = self._fuse_with_tfidf(
                textrank_results, tfidf_keywords, top_k,
                fusion_weight_tr=self.fusion_weight_tr,
            )

        return textrank_results

    def _fuse_with_tfidf(self, textrank_keywords: List[Dict],
                         tfidf_keywords: List[Dict],
                         top_k: int = 20,
                         fusion_weight_tr: float = None) -> List[Dict]:
        """将TextRank结果与TF-IDF结果加权融合。

        融合策略：
        1. 对TF-IDF分数和TextRank分数分别归一化到[0,1]
        2. 取TF-IDF Top20和TextRank Top20的并集
        3. 融合分 = fusion_weight_tr * normalized_textrank
                       + (1-fusion_weight_tr) * normalized_tfidf
        4. 取融合后Top20

        Args:
            textrank_keywords: TextRank关键词列表
            tfidf_keywords: TF-IDF关键词列表
            top_k: 最终输出的关键词数
            fusion_weight_tr: TextRank融合权重(0~1)，默认使用self.fusion_weight_tr

        Returns:
            融合后的关键词列表
        """
        if fusion_weight_tr is None:
            fusion_weight_tr = self.fusion_weight_tr
        fusion_weight_tfidf = 1.0 - fusion_weight_tr

        # 构建词->分数的字典
        tr_map = {kw['word']: kw['score'] for kw in textrank_keywords}
        tfidf_map = {kw['word']: kw['score'] for kw in tfidf_keywords}

        # 取并集
        all_words = set(tr_map.keys()) | set(tfidf_map.keys())

        if not all_words:
            return []

        # 分别归一化TF-IDF分数和TextRank分数到[0,1]
        tr_scores_list = [v for v in tr_map.values() if v > 0]
        tfidf_scores_list = [v for v in tfidf_map.values() if v > 0]

        tr_min, tr_max = (min(tr_scores_list), max(tr_scores_list)) if tr_scores_list else (0, 1)
        tfidf_min, tfidf_max = (min(tfidf_scores_list), max(tfidf_scores_list)) if tfidf_scores_list else (0, 1)

        tr_range = tr_max - tr_min if tr_max > tr_min else 1.0
        tfidf_range = tfidf_max - tfidf_min if tfidf_max > tfidf_min else 1.0

        # 计算融合分数
        fused_scores = {}
        for word in all_words:
            tr_score = tr_map.get(word, 0.0)
            tfidf_score = tfidf_map.get(word, 0.0)

            # 归一化
            tr_norm = (tr_score - tr_min) / tr_range if tr_score > 0 else 0.0
            tfidf_norm = (tfidf_score - tfidf_min) / tfidf_range if tfidf_score > 0 else 0.0

            # 融合：支持动态权重
            fused = fusion_weight_tr * tr_norm + fusion_weight_tfidf * tfidf_norm
            fused_scores[word] = round(fused, 6)

        # 按融合分排序取TopK
        sorted_words = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
        return [{"word": word, "score": score} for word, score in sorted_words[:top_k]]

    # ==================== 模块5：批量处理 ====================

    def process_documents(self, documents: List[Dict],
                          tfidf_results: List[Dict] = None,
                          top_k: int = 20) -> List[Dict]:
        """批量处理所有文档，抽取TextRank关键词。

        Args:
            documents: 分词结果列表 [{"doc_id": int, "tokens": [str]}]
            tfidf_results: TF-IDF结果列表（用于融合增强）
                           [{"doc_id": int, "keywords": [{"word": str, "score": float}]}]
            top_k: 每篇文档提取的关键词数

        Returns:
            关键词结果列表 [{"doc_id": int, "keywords": [{"word": str, "score": float}]}]
            当启用TF-IDF融合时，额外包含raw_keywords字段（原始TextRank分数）。
        """
        logger.info(f"开始批量TextRank计算，共 {len(documents)} 篇文档...")

        # 第一步：预处理所有文档，用于全局频率统计
        logger.info("  第一步：预处理所有文档...")
        all_cleaned = []
        for doc in tqdm(documents, desc="预处理"):
            tokens = doc.get('tokens', [])
            cleaned = self.preprocess(tokens)
            all_cleaned.append(cleaned)

        # 构建全局词频
        self._build_global_freq(all_cleaned)
        logger.info(f"  全局词表大小: {len(self._global_word_freq)}")

        # 构建 doc_id -> TF-IDF 映射（快速查找）
        tfidf_map = {}
        if tfidf_results:
            for entry in tfidf_results:
                tfidf_map[entry['doc_id']] = entry.get('keywords', [])

        # 迭代收敛统计（用于日志）
        iter_stats = {"total_iterations": 0, "converged": 0, "not_converged": 0}

        # 第二步：逐篇计算TextRank
        results = []
        for i, doc in enumerate(tqdm(documents, desc="TextRank计算")):
            doc_id = doc['doc_id']
            cleaned = all_cleaned[i]

            # 低频词过滤
            cleaned = self._filter_low_freq(cleaned)

            if not cleaned:
                results.append({"doc_id": doc_id, "keywords": []})
                continue

            # 构建图 + 迭代
            graph = self.build_word_graph(cleaned, window_step=self.window_step)
            if not graph:
                results.append({"doc_id": doc_id, "keywords": []})
                continue

            scores, n_iter, converged = self.textrank_iteration(graph)

            # 记录迭代统计
            iter_stats["total_iterations"] += n_iter
            if converged:
                iter_stats["converged"] += 1
            else:
                iter_stats["not_converged"] += 1

            if not scores:
                results.append({"doc_id": doc_id, "keywords": []})
                continue

            # 排序取TopK（原始TextRank分数）
            sorted_words = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            raw_keywords = [{"word": word, "score": round(score, 6)}
                            for word, score in sorted_words[:top_k]]

            # TF-IDF融合（产生归一化分数）
            fused_keywords = raw_keywords
            if self.fuse_tfidf and tfidf_results:
                doc_tfidf = tfidf_map.get(doc_id, [])
                if doc_tfidf:
                    fused_keywords = self._fuse_with_tfidf(
                        raw_keywords, doc_tfidf, top_k,
                        fusion_weight_tr=self.fusion_weight_tr,
                    )

            # 存储融合结果用于输出，同时保留原始TextRank分数
            entry = {"doc_id": doc_id, "keywords": fused_keywords}
            if self.fuse_tfidf and tfidf_results:
                entry["raw_keywords"] = raw_keywords
            results.append(entry)

        # 打印迭代收敛统计
        processed = len(results)
        if processed > 0:
            avg_iter = iter_stats["total_iterations"] / processed
            conv_rate = iter_stats["converged"] / processed * 100
            logger.info(
                f"TextRank收敛统计: "
                f"平均迭代={avg_iter:.1f}次, "
                f"收敛率={conv_rate:.1f}% "
                f"({iter_stats['converged']}/{processed}+收敛, "
                f"{iter_stats['not_converged']}未达阈值)"
            )

        logger.info(f"TextRank批量处理完成: {processed}篇文档")
        return results

    # ==================== 模块6：全局关键词排行榜 ====================

    def compute_global_keywords(self, results: List[Dict],
                                top_n: int = 500) -> List[Dict]:
        """计算全局关键词排行榜。

        统计全库每个关键词的：
        - 出现文档数（文档频率）
        - 平均TextRank得分
        取TopN输出。

        优先使用raw_keywords（原始TextRank分数），
        若无则使用keywords（融合分数）。

        Args:
            results: TextRank关键词结果列表
            top_n: 返回的TopN数量

        Returns:
            全局关键词排行榜 [{"word": str, "score": float, "doc_count": int}, ...]
        """
        logger.info(f"计算全局关键词排行榜 Top{top_n}...")

        # 词 -> [总分数, 出现文档数]
        word_stats: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])

        for entry in results:
            # 优先使用原始TextRank分数
            keywords = entry.get('raw_keywords') or entry.get('keywords', [])
            for kw in keywords:
                word = kw['word']
                score = kw['score']
                word_stats[word][0] += score
                word_stats[word][1] += 1.0

        # 计算平均分并排序
        global_keywords = []
        for word, (total_score, doc_count) in word_stats.items():
            avg_score = total_score / doc_count if doc_count > 0 else 0.0
            global_keywords.append({
                "word": word,
                "score": round(avg_score, 6),
                "doc_count": int(doc_count),
            })

        # 按平均分降序排列
        global_keywords.sort(key=lambda x: x['score'], reverse=True)

        # 取TopN
        top_global = global_keywords[:top_n]

        logger.info(f"全局关键词排行榜完成: {len(top_global)}个词（来自{len(word_stats)}个候选）")
        return top_global

    # ==================== 模块7：景区关键词画像 ====================

    def build_entity_profiles(self, results: List[Dict],
                              documents: List[Dict],
                              entity_list: List[str],
                              top_k: int = 20) -> List[Dict]:
        """构建景区关键词画像。

        对每个景区：
        1. 找出所有包含该实体名的文档
        2. 在这些文档的TextRank关键词中，计算每个词的平均分数
        3. 取TopK作为该景区的画像词

        优先使用raw_keywords（原始TextRank分数），
        若无则使用keywords（融合分数）。

        TODO [第五阶段·聚类完成后]:
        当前画像基于共现文档统计平均分，问答数据中存在多景点
        共现问题（如"兵马俑和华清宫一天能玩完吗？"），导致画像
        互相污染（兵马俑画像中可能出现华清宫/回民街等无关词）。
        第五阶段聚类后可用PMI优化（计算关键词与实体的点互信息）。

        Args:
            results: TextRank关键词结果 [{"doc_id", "keywords"}]
            documents: 原始分词文档 [{"doc_id", "tokens"}]
            entity_list: 景区名称列表
            top_k: 每个景区的画像关键词数

        Returns:
            景区画像列表：
            [{"entity": str, "keywords": [{"word": str, "score": float}, ...]}, ...]
        """
        logger.info(f"构建景区关键词画像，{len(entity_list)}个景区，TopK={top_k}...")

        # 构建 doc_id -> keywords 映射（优先使用原始TextRank分数）
        doc_keywords_map = {}
        for entry in results:
            keywords = entry.get('raw_keywords') or entry.get('keywords', [])
            doc_keywords_map[entry['doc_id']] = keywords

        # 构建 doc_id -> tokens 映射
        doc_tokens_map = {}
        for doc in documents:
            doc_tokens_map[doc['doc_id']] = doc.get('tokens', [])

        profiles = []
        entity_set = set(entity_list)

        for entity in tqdm(entity_list, desc="构建景区画像"):
            # 找出包含该实体的文档ID
            related_doc_ids = []
            for doc_id, tokens in doc_tokens_map.items():
                if entity in tokens:
                    related_doc_ids.append(doc_id)

            if not related_doc_ids:
                logger.warning(f"景区 '{entity}' 未在任何文档中出现，跳过")
                profiles.append({"entity": entity, "keywords": []})
                continue

            logger.debug(f"景区 '{entity}' 出现在 {len(related_doc_ids)} 篇文档中")

            # 统计关键词的平均TextRank分数
            word_scores: Dict[str, float] = defaultdict(float)
            word_count: Dict[str, int] = defaultdict(int)

            for doc_id in related_doc_ids:
                keywords = doc_keywords_map.get(doc_id, [])
                for kw in keywords:
                    word = kw['word']
                    score = kw['score']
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

        logger.info(f"景区关键词画像构建完成: {len(profiles)}个景区")
        return profiles

    # ==================== 工具方法 ====================

    @staticmethod
    def load_tokenized_documents(filepath: str) -> List[Dict]:
        """加载分词结果JSON文件。

        Args:
            filepath: viterbi_result_v2.json路径

        Returns:
            分词结果列表

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式错误
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            documents = json.load(f)

        if not isinstance(documents, list):
            raise ValueError(f"JSON格式错误：期望列表，实际为{type(documents)}")

        logger.info(f"加载分词结果: {len(documents)}篇文档")
        return documents

    @staticmethod
    def load_tfidf_results(filepath: str) -> List[Dict]:
        """加载TF-IDF关键词结果JSON文件。

        Args:
            filepath: tfidf_keywords.json路径

        Returns:
            TF-IDF结果列表，文件不存在时返回None
        """
        if not os.path.exists(filepath):
            logger.warning(f"TF-IDF结果文件不存在: {filepath}，跳过融合")
            return None

        with open(filepath, 'r', encoding='utf-8') as f:
            results = json.load(f)

        logger.info(f"加载TF-IDF结果: {len(results)}篇文档")
        return results

    @staticmethod
    def load_stopwords(filepath: str) -> Set[str]:
        """加载停用词表。

        Args:
            filepath: 停用词文件路径

        Returns:
            停用词集合
        """
        stopwords = set()
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    stopwords.add(word)
        logger.info(f"加载停用词: {len(stopwords)}个")
        return stopwords

    @staticmethod
    def load_domain_words(filepath: str) -> Set[str]:
        """加载领域词典。

        Args:
            filepath: 领域词典文件路径

        Returns:
            领域词集合
        """
        domain_words = set()
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word:
                    domain_words.add(word)
        logger.info(f"加载领域词典: {len(domain_words)}个词")
        return domain_words

    @staticmethod
    def export_json(data: Any, filepath: str) -> None:
        """将数据导出为JSON文件。

        Args:
            data: 要导出的数据
            filepath: 输出路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        file_size = os.path.getsize(filepath)
        logger.info(f"导出: {filepath} ({file_size} bytes)")
