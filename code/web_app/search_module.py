# -*- coding: utf-8 -*-
"""
搜索逻辑模块 - 西安旅游智能检索系统
负责加载数据、执行搜索、分类过滤、聚类过滤
"""

import json
import time
import logging
import math
import os
import sys

# 将上级目录加入路径以导入ranking模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ranking import BM25Ranker

logger = logging.getLogger(__name__)


class SearchModule:
    """搜索模块，封装所有搜索相关功能"""

    def __init__(self, config):
        """初始化搜索模块，加载所有数据"""
        self.config = config
        self.start_time = time.time()

        # 数据容器
        self.inverted_index = {}
        self.term_dictionary = {}
        self.document_length = {}
        self.cleaned_documents = {}
        self.doc_categories = {}
        self.doc_clusters = {}
        self.cluster_profiles = {}
        self.doc_keywords = {}
        self.global_keywords = []
        self.category_index = {}
        self.category_profiles = {}

        # 加载数据
        self._load_all()

        # 初始化BM25排序器
        self.ranker = self._init_ranker()

        self.load_time = time.time() - self.start_time
        logger.info(f"搜索模块初始化完成，耗时 {self.load_time:.2f} 秒")

    def _load_all(self):
        """加载所有数据文件"""
        output_dir = self.config.OUTPUT_DIR

        # 1. 加载倒排索引
        try:
            path = os.path.join(output_dir, "inverted_index.json")
            logger.info(f"加载倒排索引: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.inverted_index = json.load(f)
            logger.info(f"  倒排索引: {len(self.inverted_index)} 个词项")
        except Exception as e:
            logger.warning(f"加载倒排索引失败: {e}")

        # 2. 加载词典
        try:
            path = os.path.join(output_dir, "term_dictionary.json")
            logger.info(f"加载词典: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.term_dictionary = json.load(f)
            logger.info(f"  词典: {len(self.term_dictionary)} 个词项")
        except Exception as e:
            logger.warning(f"加载词典失败: {e}")

        # 3. 加载文档长度
        try:
            path = os.path.join(output_dir, "document_length.json")
            logger.info(f"加载文档长度: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.document_length = json.load(f)
            logger.info(f"  文档长度: {len(self.document_length)} 篇")
        except Exception as e:
            logger.warning(f"加载文档长度失败: {e}")

        # 4. 加载清洗后的文档
        try:
            path = os.path.join(output_dir, "cleaned_documents.json")
            logger.info(f"加载清洗文档: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                docs_list = json.load(f)
            self.cleaned_documents = {str(d["doc_id"]): d for d in docs_list}
            logger.info(f"  清洗文档: {len(self.cleaned_documents)} 篇")
        except Exception as e:
            logger.warning(f"加载清洗文档失败: {e}")

        # 5. 加载文档分类
        try:
            path = os.path.join(output_dir, "document_categories.json")
            logger.info(f"加载文档分类: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.doc_categories = json.load(f)
            logger.info(f"  文档分类: {len(self.doc_categories)} 篇")
        except Exception as e:
            logger.warning(f"加载文档分类失败: {e}")

        # 6. 加载文档聚类结果
        try:
            path = os.path.join(output_dir, "document_clusters.json")
            logger.info(f"加载文档聚类: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.doc_clusters = json.load(f)
            logger.info(f"  文档聚类: {len(self.doc_clusters)} 篇")
        except Exception as e:
            logger.warning(f"加载文档聚类失败: {e}")

        # 7. 加载聚类画像
        try:
            path = os.path.join(output_dir, "cluster_profiles.json")
            logger.info(f"加载聚类画像: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.cluster_profiles = json.load(f)
            logger.info(f"  聚类画像: {len(self.cluster_profiles)} 个簇")
        except Exception as e:
            logger.warning(f"加载聚类画像失败: {e}")

        # 8. 加载文档关键词
        try:
            path = os.path.join(output_dir, "final_keywords.json")
            logger.info(f"加载文档关键词: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                kw_list = json.load(f)
            self.doc_keywords = {str(k["doc_id"]): k["keywords"] for k in kw_list}
            logger.info(f"  文档关键词: {len(self.doc_keywords)} 篇")
        except Exception as e:
            logger.warning(f"加载文档关键词失败: {e}")

        # 9. 加载全局关键词（优先使用 hot_keywords.json）
        hot_kw_path = os.path.join(os.path.dirname(__file__), 'static', 'data', 'hot_keywords.json')
        if os.path.exists(hot_kw_path):
            try:
                with open(hot_kw_path, 'r', encoding='utf-8') as f:
                    self.global_keywords = json.load(f)
                logger.info(f"  全局关键词 (hot_keywords.json): {len(self.global_keywords)} 个")
            except Exception as e:
                logger.warning(f"加载 hot_keywords.json 失败: {e}")
                self.global_keywords = []
        else:
            # 回退：使用旧版 global_final_keywords.json
            try:
                path = os.path.join(output_dir, "global_final_keywords.json")
                logger.info(f"加载全局关键词 (回退): {path}")
                with open(path, 'r', encoding='utf-8') as f:
                    self.global_keywords = json.load(f)
                logger.info(f"  全局关键词: {len(self.global_keywords)} 个")
            except Exception as e:
                logger.warning(f"加载全局关键词失败: {e}")

        # 10. 加载分类索引
        try:
            path = os.path.join(output_dir, "category_index.json")
            logger.info(f"加载分类索引: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.category_index = json.load(f)
        except Exception as e:
            logger.warning(f"加载分类索引失败: {e}")

        # 10b. 加载景区经纬度数据（用于地图打点）
        self.attraction_geo = {}
        try:
            geo_path = os.path.join(output_dir, "attraction_geo.json")
            print(f"[DEBUG] 尝试加载经纬度: {geo_path}, 存在={os.path.exists(geo_path)}")
            if os.path.exists(geo_path):
                with open(geo_path, 'r', encoding='utf-8') as f:
                    self.attraction_geo = json.load(f)
                logger.info(f"  景区经纬度: {len(self.attraction_geo)} 个地标")
            else:
                logger.info("  景区经纬度数据不存在（跳过，不影响搜索功能）")
        except Exception as e:
            logger.warning(f"加载景区经纬度失败: {e}")

        # 10c. 加载自动补全索引
        self.autocomplete_index = {}
        self._all_autocomplete_words = []  # 用于子串匹配回退
        ac_path = os.path.join(os.path.dirname(__file__), 'static', 'data', 'autocomplete_index.json')
        all_words_path = os.path.join(os.path.dirname(__file__), 'static', 'data', 'autocomplete_all_words.json')
        if os.path.exists(ac_path):
            try:
                with open(ac_path, 'r', encoding='utf-8') as f:
                    self.autocomplete_index = json.load(f)
                # 加载扁平词表（所有候选词，不受 truncation 影响）
                if os.path.exists(all_words_path):
                    with open(all_words_path, 'r', encoding='utf-8') as f2:
                        self._all_autocomplete_words = json.load(f2)
                else:
                    # 回退：从前缀索引重建
                    seen_texts = set()
                    for entries in self.autocomplete_index.values():
                        for e in entries:
                            if e['text'] not in seen_texts:
                                seen_texts.add(e['text'])
                                self._all_autocomplete_words.append(e)
                logger.info(f"  自动补全索引: {len(self.autocomplete_index)} 前缀, "
                           f"{sum(len(v) for v in self.autocomplete_index.values())} 条目, "
                           f"{len(self._all_autocomplete_words)} 独立词")
            except Exception as e:
                logger.warning(f"加载自动补全索引失败: {e}")

        # 11. 加载分类画像
        try:
            path = os.path.join(output_dir, "category_profiles.json")
            logger.info(f"加载分类画像: {path}")
            with open(path, 'r', encoding='utf-8') as f:
                self.category_profiles = json.load(f)
        except Exception as e:
            logger.warning(f"加载分类画像失败: {e}")

        # 12. 加载领域词（用于实体名匹配）
        self.domain_words = set()
        try:
            path = self.config.DOMAIN_WORDS_FILE_V2
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        self.domain_words.add(word)
            logger.info(f"加载领域词表: {len(self.domain_words)} 个词")
        except Exception as e:
            logger.warning(f"加载领域词表失败: {e}")

        # 13. 加载索引统计信息
        self.total_documents = 0
        self.avg_doc_length = 44.3
        try:
            path = os.path.join(output_dir, "index_statistics.json")
            with open(path, 'r', encoding='utf-8') as f:
                stats = json.load(f)
            self.total_documents = stats.get("total_documents", 0)
            self.avg_doc_length = stats.get("average_doc_length", 44.3)
        except Exception as e:
            logger.warning(f"加载索引统计失败: {e}")

    def _init_ranker(self):
        """初始化BM25Ranker"""
        ranker = BM25Ranker(self.config)
        ranker.inverted_index = self.inverted_index
        ranker.term_dictionary = self.term_dictionary
        ranker.document_length = self.document_length
        ranker.total_documents = self.total_documents
        ranker.average_doc_length = self.avg_doc_length
        ranker._loaded = True
        return ranker

    def tokenize(self, query):
        """简单分词：先在倒排索引中匹配，再逐字切分"""
        if not query or not query.strip():
            return []
        query = query.strip()

        tokens = []
        n = len(query)
        i = 0

        # 优先尝试在倒排索引中匹配最长词
        while i < n:
            matched = False
            # 从最长开始匹配 (最长支持10字)
            for end in range(min(n, i + 10), i, -1):
                word = query[i:end]
                if word in self.inverted_index:
                    tokens.append(word)
                    i = end
                    matched = True
                    break
            if not matched:
                # 单字
                tokens.append(query[i])
                i += 1

        return tokens

    def search(self, query, category=None, cluster=None, page=1, page_size=10):
        """执行搜索

        Args:
            query: 查询字符串
            category: 分类过滤 (可选)
            cluster: 聚类簇ID过滤 (可选)
            page: 页码 (从1开始)
            page_size: 每页结果数

        Returns:
            包含搜索结果和元数据的字典
        """
        search_start = time.time()

        # 1. 分词
        tokens = self.tokenize(query)

        # 空查询 + 分类 = 分类浏览模式：使用 category_index 返回该分类全部文档
        if not tokens and category:
            doc_ids = self.category_index.get(category, [])
            logger.info(f"分类浏览模式: category={category}, doc_ids={len(doc_ids)}")
            # 给每篇文档赋默认分
            scored = [(int(did), 1.0) for did in doc_ids]
            # 进入重排序和分页流程（跳过 BM25 排名）
            category_counts = self.get_category_counts([int(did) for did in doc_ids])
            cluster_labels = []
            total = len(scored)
            total_pages = max(1, (total + page_size - 1) // page_size)
            page = max(1, min(page, total_pages))
            start = (page - 1) * page_size
            end = start + page_size
            page_docs = scored[start:end]

            results = []
            for doc_id, _ in page_docs:
                doc = self.cleaned_documents.get(str(doc_id), {})
                cat = self.doc_categories.get(f"doc_{doc_id}", {})
                kw = self.doc_keywords.get(str(doc_id), [])
                content = doc.get("content", "")
                summary = content[:150] if content else "暂无内容"
                if len(content) > 150:
                    summary += "..."

                results.append({
                    "doc_id": doc_id,
                    "title": doc.get("title", f"文档{doc_id}"),
                    "summary": summary,
                    "keywords": [k.get("word", "") for k in kw[:8]],
                    "source": doc.get("source", "qa"),
                    "category": cat.get("category", "unknown"),
                    "probability": round(cat.get("probability", 0), 4),
                    "bm25_score": 0,
                    "final_score": 0
                })

            search_time = round((time.time() - search_start) * 1000, 2)
            logger.info(f"分类浏览完成: '{query}' category={category} -> {total} 结果, 耗时 {search_time}ms")
            print(f"[DEBUG] category filter applied: {category}, docs returned: {total}")
            return {
                "query": query or "",
                "total": total,
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
                "results": results,
                "cluster_labels": cluster_labels,
                "category_counts": category_counts,
                "time": search_time
            }

        if not tokens:
            return {
                "query": query,
                "total": 0,
                "page": page,
                "page_size": page_size,
                "total_pages": 0,
                "results": [],
                "cluster_labels": [],
                "category_counts": {},
                "time": 0
            }

        logger.info(f"搜索 '{query}' -> 分词: {tokens}")

        # 2. 倒排召回（含长词前缀扩展）
        candidate_doc_ids = set()
        expanded_tokens = list(tokens)
        for token in tokens:
            if token in self.inverted_index:
                for entry in self.inverted_index[token]:
                    candidate_doc_ids.add(entry["doc_id"])
            # 长词前缀扩展：对于 >=3 字的 token，尝试用更短前缀召回
            # 例如 token="兵马俑怎么" → 也召回 "兵马俑" 的文档
            if len(token) >= 3:
                for end in range(len(token) - 1, 1, -1):
                    prefix = token[:end]
                    if prefix in self.inverted_index and prefix not in expanded_tokens:
                        expanded_tokens.append(prefix)
                        for entry in self.inverted_index[prefix]:
                            candidate_doc_ids.add(entry["doc_id"])
                        break  # 只需要最长的有效前缀
        logger.info(f"  扩展后分词: {expanded_tokens}")

        if not candidate_doc_ids:
            return {
                "query": query,
                "total": 0,
                "page": page,
                "page_size": page_size,
                "total_pages": 0,
                "results": [],
                "cluster_labels": [],
                "category_counts": {},
                "time": round((time.time() - search_start) * 1000, 2)
            }

        # 3. BM25排序（使用扩展后的词项，确保前缀词也参与打分）
        scored = self.ranker.rank(expanded_tokens, list(candidate_doc_ids))

        # 4. 分类过滤
        if category and category in self.config.CATEGORY_CN:
            filtered = []
            for doc_id, score in scored:
                cat_info = self.doc_categories.get(f"doc_{doc_id}", {})
                if cat_info.get("category") == category:
                    filtered.append((doc_id, score))
            scored = filtered

        # 5. 聚类过滤
        if cluster is not None:
            cluster = int(cluster)
            filtered = []
            for doc_id, score in scored:
                cluster_info = self.doc_clusters.get(f"doc_{doc_id}", {})
                if cluster_info.get("cluster") == cluster:
                    filtered.append((doc_id, score))
            scored = filtered

        # 5.5 重排序 (Rerank): 景区官方文档优先
        reranked = self._rerank(scored, query, expanded_tokens)
        # reranked: [(doc_id, bm25_score, final_score, source), ...]

        # 6. 计算分类统计 (基于全部搜索结果)
        category_counts = self.get_category_counts([did for did, _, _, _ in reranked])

        # 7. 生成聚类标签 (基于全部搜索结果)
        all_result_ids = [did for did, _, _, _ in reranked]
        cluster_labels = self.generate_cluster_labels(tokens, all_result_ids)

        # 8. 分页 (使用 final_score 排序)
        total = len(reranked)
        total_pages = max(1, (total + page_size - 1) // page_size)
        page = max(1, min(page, total_pages))
        start = (page - 1) * page_size
        end = start + page_size
        page_docs = reranked[start:end]

        # 9. 组装结果
        results = []
        for doc_id, bm25_score, final_score, source in page_docs:
            doc = self.cleaned_documents.get(str(doc_id), {})
            cat = self.doc_categories.get(f"doc_{doc_id}", {})
            kw = self.doc_keywords.get(str(doc_id), [])

            # 从内容生成摘要 (取前150字)
            content = doc.get("content", "")
            summary = content[:150] if content else "暂无内容"
            if len(content) > 150:
                summary += "..."

            # 高亮关键词
            summary = self.highlight_keywords(summary, tokens)

            # 经纬度（从景区经纬度索引匹配）
            title = doc.get("title", f"文档{doc_id}")
            geo = self.attraction_geo.get(title, None)
            if geo:
                print(f"[DEBUG] 匹配经纬度: {title} -> {geo}")

            # 展示信息（供地图 InfoWindow 使用）
            meta = doc.get("metadata", {})
            address = meta.get("地址", "") or ""
            ticket = meta.get("票价", "") or ""
            rating = meta.get("评分", "") or ""

            results.append({
                "doc_id": doc_id,
                "title": title,
                "summary": summary,
                "keywords": [k.get("word", "") for k in kw[:8]],
                "source": source,
                "category": cat.get("category", "unknown"),
                "probability": round(cat.get("probability", 0), 4),
                "bm25_score": round(bm25_score, 2),
                "final_score": round(final_score, 2),
                "lat": geo["lat"] if geo else None,
                "lng": geo["lng"] if geo else None,
                "address": address,
                "ticket": ticket,
                "rating": rating
            })

        search_time = round((time.time() - search_start) * 1000, 2)
        logger.info(f"搜索完成: '{query}' -> {total} 结果, 耗时 {search_time}ms")

        return {
            "query": query,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "results": results,
            "cluster_labels": cluster_labels,
            "category_counts": category_counts,
            "time": search_time
        }

    # ==================== 重排序方法 ====================

    def _is_entity_prefix(self, token: str) -> bool:
        """检查 token 是否是领域词表某个词的前缀（用于捕获"兵马俑"匹配"兵马俑门票"等）。
        先检查精确匹配，再检查前缀匹配。
        """
        if token in self.domain_words:
            return True
        # 前缀匹配：对于至少2个字符的token，检查是否作为领域词的前缀
        if len(token) >= 2:
            for dw in self.domain_words:
                if dw.startswith(token):
                    return True
        return False

    def _get_doc_entity_name(self, doc: dict) -> str:
        """从文档中提取实体名称。
        对于景区文档，优先从标题中提取领域词表中存在的词作为实体名。
        """
        if doc.get("source") != "attraction":
            return ""
        title = doc.get("title", "")
        if not title:
            return ""
        # 检查标题中的最长领域词匹配
        matched = ""
        for dw in sorted(self.domain_words, key=len, reverse=True):
            if dw in title:
                matched = dw
                break
        return matched

    def _rerank(self, scored: list, query: str, tokens: list) -> list:
        """BM25重排序：对结果按业务规则加权，景区官方文档优先。

        加权规则:
          - source="attraction" (景区官方) → ×2.5
          - 标题包含任一词 → ×2.0
          - 实体名完全匹配 → ×2.0

        Args:
            scored: BM25排序结果 [(doc_id, bm25_score), ...]
            query: 原始查询字符串
            tokens: 分词后的查询词列表

        Returns:
            [(doc_id, bm25_score, final_score, source), ...] 按final_score降序
        """
        reranked = []
        query_stripped = query.strip()

        for doc_id, bm25_score in scored:
            doc = self.cleaned_documents.get(str(doc_id), {})
            source = doc.get("source", "qa")
            title = doc.get("title", "")

            final_score = bm25_score

            # Boost 1: 景区官方文档 source="attraction" → ×2.5
            if source == "attraction":
                final_score *= 2.5

            # Boost 2: 标题包含任一词 → ×2.0
            for token in tokens:
                if token and title and token in title:
                    final_score *= 2.0
                    break

            # Boost 3: 实体名完全匹配 → 额外 ×2.0（仅对景区文档生效）
            # 匹配条件A: 查询词/分词在领域词表中（精确匹配或前缀匹配）
            # 匹配条件B: 查询词完全匹配文档标题推导的实体名
            entity_matched = False
            if source == "attraction":
                # 条件A: 查询词直接出现在领域词表中（精确匹配或前缀匹配）
                if self._is_entity_prefix(query_stripped):
                    entity_matched = True
                else:
                    for token in tokens:
                        if self._is_entity_prefix(token):
                            entity_matched = True
                            break
                # 条件B: 查询词匹配标题推导的实体名
                if not entity_matched:
                    doc_entity = self._get_doc_entity_name(doc)
                    if doc_entity and query_stripped == doc_entity:
                        entity_matched = True

            if entity_matched:
                final_score *= 2.0

            reranked.append((doc_id, bm25_score, final_score, source))

        # 按 final_score 降序排序
        reranked.sort(key=lambda x: -x[2])

        # 日志：打印前5条用于调试
        if reranked:
            top5_log = "; ".join(
                f"doc_id={did} bm25={b:.2f} final={f:.2f} src={s}"
                for did, b, f, s in reranked[:5]
            )
            logger.info(f"重排序: query='{query}' | Top5: {top5_log}")

        return reranked

    def highlight_keywords(self, text, keywords):
        """在文本中高亮关键词"""
        if not keywords:
            return text
        for kw in keywords:
            if kw and kw in text:
                text = text.replace(kw, f'<em class="highlight">{kw}</em>')
        return text

    def get_category_counts(self, doc_ids):
        """统计搜索结果中各分类的文档数"""
        counts = {}
        for cat in self.config.CATEGORY_CN:
            counts[cat] = 0
        for doc_id in doc_ids:
            cat_info = self.doc_categories.get(f"doc_{doc_id}", {})
            cat = cat_info.get("category", "unknown")
            if cat in counts:
                counts[cat] += 1
            elif cat != "unknown":
                counts[cat] = counts.get(cat, 0) + 1
        return counts

    def generate_cluster_labels(self, tokens, doc_ids):
        """生成搜索结果聚类标签

        基于搜索结果文档的已有聚类信息，生成标签列表。
        如果没有已有聚类信息，则返回空列表。
        """
        if not doc_ids:
            return []

        # 统计搜索结果中各个簇的文档数
        cluster_doc_count = {}
        for doc_id in doc_ids:
            cluster_info = self.doc_clusters.get(f"doc_{doc_id}", {})
            cid = cluster_info.get("cluster")
            if cid is not None:
                key = f"cluster_{cid}"
                if key not in cluster_doc_count:
                    cluster_doc_count[key] = {"cluster_id": cid, "count": 0}
                cluster_doc_count[key]["count"] += 1

        if not cluster_doc_count:
            return []

        # 从cluster_profiles中获取标签信息
        labels = []
        for key, info in cluster_doc_count.items():
            profile = self.cluster_profiles.get(key, {})
            label = profile.get("label", f"簇{info['cluster_id']}")
            labels.append({
                "cluster_id": info["cluster_id"],
                "label": label,
                "count": info["count"],
                "keywords": profile.get("keywords", [])
            })

        # 按文档数降序排列
        labels.sort(key=lambda x: -x["count"])
        return labels

    def get_categories(self):
        """获取所有分类导航数据"""
        categories = {}
        for cat, cn_name in self.config.CATEGORY_CN.items():
            # 获取该类别的文档数量
            cat_docs = self.category_index.get(cat, [])
            count = len(cat_docs)

            # 获取Top5关键词
            profiles = self.category_profiles.get(cat, [])
            keywords_top5 = [p["word"] for p in profiles[:5]]

            categories[cat] = {
                "count": count,
                "name_cn": cn_name,
                "keywords_top5": keywords_top5
            }
        return categories

    def get_global_keywords(self, top_n=50):
        """获取全局Top关键词（用于词云）"""
        kws = self.global_keywords[:top_n]
        return [{"word": k["word"], "score": round(k.get("score", 0), 2)} for k in kws]

    # ==================== 自动补全 ====================

    def get_autocomplete(self, query, category=None, max_results=10):
        """
        搜索下拉提示（Autocomplete）v3。
        
        匹配策略（三级）：
          1. 前缀直接匹配：prefix_index[query] → O(1) 查找
          2. 子串回退匹配：遍历所有词，query in text
          3. 合并结果，按 score 降序取 top N
        
        参数:
            query: 用户输入的查询字符串
            category: 可选过滤分类（如 '景区' → 'attraction'）
            max_results: 最大返回结果数（默认 10）
        
        返回:
            [{"text": "...", "type": "attraction|domain|qa"}, ...]
        """
        query = query.strip()
        if not query or not self.autocomplete_index:
            return []

        import copy
        # 前缀取一半，另一半留给子串匹配（保证"城"能匹配到"西安城墙"）
        prefix_max = max(3, max_results // 2)

        # 1) 前缀直接匹配（O(1)）
        prefix_results = [copy.copy(c) for c in self.autocomplete_index.get(query, [])[:prefix_max]]

        # 2) 子串匹配回退（始终执行，支持"城"匹配"西安城墙"等）
        substring_results = []
        if self._all_autocomplete_words:
            matched_texts = {c['text'] for c in prefix_results}
            for entry in self._all_autocomplete_words:
                if entry['text'] in matched_texts:
                    continue
                if query in entry['text']:
                    substring_results.append(copy.copy(entry))
                    if len(substring_results) >= max_results:
                        break

        # 3) 合并：前缀结果加 score_bonus 确保排在前面
        for c in prefix_results:
            c['score'] = c.get('score', 0) + 100000
        candidates = prefix_results + substring_results

        # 4) 按 score 降序排列
        candidates.sort(key=lambda x: -x.get('score', 0))

        # 5) 可选：按分类过滤
        if category:
            category_to_type = {
                '景区': 'attraction', '美食': 'food', '住宿': 'hotel',
                '交通': 'transport', '购物': 'shopping', '攻略': 'guide',
                'attraction': 'attraction', 'food': 'food', 'hotel': 'hotel',
                'transport': 'transport', 'shopping': 'shopping', 'guide': 'guide'
            }
            target_type = category_to_type.get(category)
            if target_type:
                candidates = [m for m in candidates if m.get('type') == target_type]

        # 5) 取前 N 条
        result = [{'text': m['text'], 'type': m.get('type', 'domain')}
                  for m in candidates[:max_results]]
        return result
