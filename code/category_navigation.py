# -*- coding: utf-8 -*-
"""
第五阶段B：分类目录导航检索系统
核心类：CategoryNavigator / DisplayManager / EvaluationModule

提供分类导航、关键词画像查看、文档摘要展示等交互功能。
"""

import json
import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

logger = logging.getLogger(__name__)


# ============================================================================
# CategoryNavigator：核心数据处理器
# ============================================================================

class CategoryNavigator:
    """分类导航核心引擎，负责加载各类数据并提供结构化导航接口。"""

    def __init__(self, config):
        """
        初始化导航器，加载所有输入文件。

        Args:
            config: 配置模块（config.py），包含所有路径常量。

        Raises:
            FileNotFoundError: 任一必需输入文件缺失时抛出。
            json.JSONDecodeError: JSON文件损坏时抛出。
        """
        self.config = config

        # 映射: doc_id (int) -> {"category": str, "probability": float}
        self.doc_categories: Dict[int, Dict[str, Any]] = {}
        # 映射: category -> [doc_id, ...]
        self.category_index: Dict[str, List[int]] = {}
        # 映射: category -> [{"word": str, "avg_score": float}, ...]
        self.category_profiles: Dict[str, List[Dict[str, Any]]] = {}
        # 映射: doc_id -> {"tokens": [str]}
        self.viterbi_data: Dict[int, Dict[str, Any]] = {}
        # 映射: doc_id -> {"title": str, "content": str, "source": str, ...}
        self.cleaned_docs: Dict[int, Dict[str, Any]] = {}
        # 映射: doc_id -> [{"word": str, "final_score": float}, ...]
        self.final_keywords: Dict[int, List[Dict[str, Any]]] = {}
        # 映射: category -> int
        self.category_distribution: Dict[str, int] = {}

        self._load_all()

    # ------------------------------------------------------------------
    # 内部加载方法
    # ------------------------------------------------------------------

    def _load_all(self):
        """依次加载所有输入文件，附带进度提示。"""
        loaders = [
            ("文档分类结果", self._load_doc_categories),
            ("类别索引", self._load_category_index),
            ("类别关键词画像", self._load_category_profiles),
            ("Viterbi分词结果", self._load_viterbi),
            ("清洗文档库", self._load_cleaned_docs),
            ("融合关键词", self._load_final_keywords),
            ("类别分布", self._load_category_distribution),
        ]
        for name, func in loaders:
            logger.info("正在加载 %s ...", name)
            func()

    def _safe_load_json(self, path: str) -> Any:
        """安全加载JSON文件，提供清晰的异常信息。"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"输入文件不存在: {path}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise json.JSONDecodeError(
                f"JSON解析失败 [{path}]: {e.msg}", e.doc, e.pos
            )

    def _load_doc_categories(self):
        """加载 document_categories.json。"""
        raw = self._safe_load_json(self.config.CATEGORY_NAV_DOC_CATEGORIES)
        for doc_key, info in raw.items():
            # doc_key 格式: "doc_1" -> 1
            doc_id = int(doc_key.replace("doc_", ""))
            self.doc_categories[doc_id] = {
                "category": info["category"],
                "probability": info.get("probability", 1.0),
            }
        logger.info("  已加载 %d 篇文档的分类结果", len(self.doc_categories))

    def _load_category_index(self):
        """加载 category_index.json。"""
        raw = self._safe_load_json(self.config.CATEGORY_NAV_CATEGORY_INDEX)
        self.category_index = {k: v for k, v in raw.items()}
        logger.info(
            "  已加载 %d 个类别的文档索引", len(self.category_index)
        )

    def _load_category_profiles(self):
        """加载 category_profiles.json。"""
        raw = self._safe_load_json(self.config.CATEGORY_NAV_CATEGORY_PROFILES)
        self.category_profiles = raw

    def _load_viterbi(self):
        """加载 viterbi_result_v2.json。"""
        raw = self._safe_load_json(self.config.CATEGORY_NAV_VITERBI)
        if isinstance(raw, list):
            self.viterbi_data = {item["doc_id"]: item for item in raw}
        elif isinstance(raw, dict):
            self.viterbi_data = raw
        logger.info("  已加载 %d 篇Viterbi分词结果", len(self.viterbi_data))

    def _load_cleaned_docs(self):
        """加载 cleaned_documents.json。"""
        raw = self._safe_load_json(self.config.CATEGORY_NAV_CLEANED_DOCS)
        if isinstance(raw, list):
            self.cleaned_docs = {item["doc_id"]: item for item in raw}
        elif isinstance(raw, dict):
            self.cleaned_docs = raw
        logger.info("  已加载 %d 篇清洗文档", len(self.cleaned_docs))

    def _load_final_keywords(self):
        """加载 final_keywords.json。"""
        raw = self._safe_load_json(self.config.CATEGORY_NAV_FINAL_KEYWORDS)
        if isinstance(raw, list):
            self.final_keywords = {
                item["doc_id"]: item["keywords"]
                for item in raw if "keywords" in item
            }
        elif isinstance(raw, dict):
            self.final_keywords = raw
        logger.info("  已加载 %d 篇文档的关键词", len(self.final_keywords))

    def _load_category_distribution(self):
        """加载 category_distribution.json。"""
        raw = self._safe_load_json(
            self.config.CATEGORY_NAV_CATEGORY_DISTRIBUTION
        )
        self.category_distribution = raw

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def list_categories(self) -> List[Dict[str, Any]]:
        """
        返回6个类别的列表（含中英文名和文档数）。

        Returns:
            [{"en": "attraction", "cn": "景区", "doc_count": 3594}, ...]
        """
        result = []
        for en_name, cn_name in zip(
            self.config.CATEGORIES, self.config.CATEGORY_LABELS_CN
        ):
            count = self.category_distribution.get(en_name, 0)
            result.append({
                "en": en_name,
                "cn": cn_name,
                "doc_count": count,
            })
        return result

    def get_docs_by_category(
        self, category: str, page: int = 1, page_size: int = 20
    ) -> Dict[str, Any]:
        """
        按类别分页获取文档列表，按分类概率降序排列。

        Args:
            category: 类别英文名（如 "attraction"）。
            page: 页码（从1开始）。
            page_size: 每页条数。

        Returns:
            {
                "total": int,
                "page": int,
                "page_size": int,
                "total_pages": int,
                "docs": [
                    {
                        "doc_id": int,
                        "title": str,
                        "summary": str,
                        "category_prob": float,
                        "keywords": [str, ...],
                    },
                    ...
                ],
            }
        """
        doc_ids = self.category_index.get(category, [])
        if not doc_ids:
            return {
                "total": 0, "page": page, "page_size": page_size,
                "total_pages": 0, "docs": [],
            }

        # 按分类概率降序排列
        doc_items = []
        for doc_id in doc_ids:
            info = self.doc_categories.get(doc_id, {})
            prob = info.get("probability", 0.0) if info else 0.0
            doc_items.append((doc_id, prob))
        doc_items.sort(key=lambda x: x[1], reverse=True)

        # 分页
        total = len(doc_items)
        total_pages = max(1, (total + page_size - 1) // page_size)
        start = (page - 1) * page_size
        end = start + page_size
        page_items = doc_items[start:end]

        docs = []
        for doc_id, prob in page_items:
            title = self._get_doc_title(doc_id)
            summary = self.get_doc_summary(
                doc_id, self.config.CATEGORY_NAV_SUMMARY_MAX_LEN
            )
            kw_list = self._get_doc_keywords(doc_id, top_n=5)
            docs.append({
                "doc_id": doc_id,
                "title": title,
                "summary": summary,
                "category_prob": round(prob, 4),
                "keywords": kw_list,
            })

        return {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "docs": docs,
        }

    def get_category_keywords(
        self, category: str, top_n: int = 50
    ) -> List[Dict[str, Any]]:
        """
        获取类别的TopN关键词画像。

        Args:
            category: 类别英文名。
            top_n: 返回关键词数量（默认50）。

        Returns:
            [{"word": str, "avg_score": float}, ...]
        """
        profiles = self.category_profiles.get(category, [])
        return profiles[:top_n]

    def get_doc_summary(self, doc_id: int, max_len: int = 120) -> str:
        """
        生成文档摘要：从 cleaned_documents 的 content 截取前 max_len 字。

        Args:
            doc_id: 文档ID。
            max_len: 摘要最大长度。

        Returns:
            截取后的摘要文本。
        """
        doc = self.cleaned_docs.get(doc_id)
        if doc is None:
            return f"文档{doc_id}"

        content = doc.get("content", "")
        if not content:
            return f"文档{doc_id}"

        # 去除首尾空白
        content = content.strip()
        if len(content) <= max_len:
            return content
        return content[:max_len] + "..."

    def highlight_keywords(
        self, text: str, keywords: List[str]
    ) -> str:
        """
        在文本中用 **word** 高亮关键词。

        Args:
            text: 原始文本。
            keywords: 需要高亮的关键词列表。

        Returns:
            标记后的文本。
        """
        if not self.config.CATEGORY_NAV_KEYWORD_HIGHLIGHT or not keywords:
            return text

        # 按词长降序排列，避免短词先匹配导致长词无法完全匹配
        sorted_kw = sorted(keywords, key=len, reverse=True)
        for kw in sorted_kw:
            if not kw.strip():
                continue
            # 只替换完整的词（不替换已高亮部分的一部分）
            text = text.replace(kw, f"**{kw}**")
        return text

    def get_all_categories_summary(self) -> List[Dict[str, Any]]:
        """
        返回所有类别的概览信息（文档数 + Top5关键词 + 平均概率）。

        Returns:
            [{"en": str, "cn": str, "doc_count": int,
              "top5_keywords": [str], "avg_probability": float}, ...]
        """
        result = []
        for en_name, cn_name in zip(
            self.config.CATEGORIES, self.config.CATEGORY_LABELS_CN
        ):
            count = self.category_distribution.get(en_name, 0)
            profiles = self.category_profiles.get(en_name, [])
            top5 = [p["word"] for p in profiles[:5]]

            # 计算平均概率
            doc_ids = self.category_index.get(en_name, [])
            if doc_ids:
                probs = [
                    self.doc_categories.get(did, {}).get("probability", 0.0)
                    for did in doc_ids
                ]
                avg_prob = round(sum(probs) / len(probs), 4) if probs else 0.0
            else:
                avg_prob = 0.0

            result.append({
                "en": en_name,
                "cn": cn_name,
                "doc_count": count,
                "top5_keywords": top5,
                "avg_probability": avg_prob,
            })
        return result

    def search_in_category(
        self, category: str, query: str
    ) -> List[Dict[str, Any]]:
        """
        在特定类别内搜索包含 query 词的文档（基于 cleaned_docs 的 title + content）。

        Args:
            category: 类别英文名。
            query: 搜索关键词。

        Returns:
            [{"doc_id": int, "title": str, "summary": str,
              "category_prob": float, "keywords": [str]}, ...]
        """
        doc_ids = self.category_index.get(category, [])
        results = []
        query_lower = query.lower()

        for doc_id in doc_ids:
            doc = self.cleaned_docs.get(doc_id)
            if doc is None:
                continue
            title = doc.get("title", "") or ""
            content = doc.get("content", "") or ""
            text = (title + " " + content).lower()

            if query_lower not in text:
                continue

            # 加入结果
            prob = self.doc_categories.get(doc_id, {}).get(
                "probability", 0.0
            )
            summary = self.get_doc_summary(
                doc_id, self.config.CATEGORY_NAV_SUMMARY_MAX_LEN
            )
            kw_list = self._get_doc_keywords(doc_id, top_n=5)

            # 如果标题为空，使用默认标题
            final_title = title if title else f"文档{doc_id}"
            # 对于QA文档，尝试使用source判断
            if not final_title and doc.get("source") == "qa":
                final_title = self._get_doc_title(doc_id)

            results.append({
                "doc_id": doc_id,
                "title": final_title,
                "summary": summary,
                "category_prob": round(prob, 4),
                "keywords": kw_list,
            })

        return results

    # ------------------------------------------------------------------
    # 内部辅助方法
    # ------------------------------------------------------------------

    def _get_doc_title(self, doc_id: int) -> str:
        """获取文档标题，处理空标题等特殊情况。"""
        doc = self.cleaned_docs.get(doc_id)
        if doc is None:
            return f"文档{doc_id}"
        title = doc.get("title", "").strip()
        if title:
            return title
        # QA类文档
        if doc.get("source") == "qa":
            content = doc.get("content", "")
            # 取content前20字作为标题
            short = content[:20].strip() if content else ""
            return short if short else f"问答文档{doc_id}"
        return f"文档{doc_id}"

    def _get_doc_keywords(
        self, doc_id: int, top_n: int = 5
    ) -> List[str]:
        """获取文档TopN关键词（仅词）。"""
        kw_list = self.final_keywords.get(doc_id, [])
        if not kw_list:
            return []
        # 按 final_score 降序
        sorted_kw = sorted(
            kw_list, key=lambda x: x.get("final_score", 0), reverse=True
        )
        return [item["word"] for item in sorted_kw[:top_n]]


# ============================================================================
# DisplayManager：CLI展示管理器
# ============================================================================

class DisplayManager:
    """CLI展示管理器，负责格式化输出导航信息。"""

    SEPARATOR = "=" * 55
    DIVIDER = "-" * 55

    def show_category_list(self, categories: List[Dict[str, Any]]):
        """
        显示类别表格。

        Args:
            categories: list_categories() 的返回值。
        """
        print("\n" + self.SEPARATOR)
        print("  分类目录导航 - 类别列表")
        print(self.SEPARATOR)
        print(f"  {'编号':<4} {'中文名':<8} {'英文名':<20} {'文档数':<8}")
        print(self.DIVIDER)
        for i, cat in enumerate(categories, 1):
            print(
                f"  {i:<4} {cat['cn']:<8} {cat['en']:<20} {cat['doc_count']:<8}"
            )
        print(self.SEPARATOR)

    def show_doc_list(
        self,
        result: Dict[str, Any],
        page: int,
        page_size: int,
        cat_cn: str = "",
        cat_en: str = "",
    ):
        """
        分页显示文档列表。

        Args:
            result: get_docs_by_category() 的返回值。
            page: 当前页码。
            page_size: 每页大小。
            cat_cn: 类别中文名。
            cat_en: 类别英文名。
        """
        total = result["total"]
        total_pages = result["total_pages"]
        docs = result["docs"]

        header = f"类别: {cat_cn} ({cat_en}) | 文档数: {total}"
        print("\n" + self.SEPARATOR)
        print(f"  {header}")
        print(f"  第 {page}/{total_pages} 页 (每页 {page_size} 条)")
        print(self.SEPARATOR)

        if not docs:
            print("  (空)")
            print(self.SEPARATOR)
            return

        for idx, doc in enumerate(docs, 1):
            doc_id = doc["doc_id"]
            prob = doc["category_prob"]
            title = doc["title"]
            summary = doc["summary"]
            keywords = ", ".join(doc["keywords"])

            print(f"  文档 #{doc_id} | 概率: {prob}")
            print(f"  标题: {title}")
            print(f"  摘要: {summary}")
            if keywords:
                print(f"  关键词: {keywords}")
            if idx < len(docs):
                print(self.DIVIDER)

        print(self.SEPARATOR)
        print(f"  第 {page}/{total_pages} 页 | 共 {total} 条")

    def show_doc_detail(self, doc: Dict[str, Any]):
        """
        显示单篇文档详情。

        Args:
            doc: 文档详情字典（含 doc_id, title, summary,
                 category_prob, keywords）。
        """
        print("\n" + self.SEPARATOR)
        print(f"  文档详情 - 文档 #{doc['doc_id']}")
        print(self.SEPARATOR)
        print(f"  标题: {doc.get('title', '')}")
        print(f"  分类概率: {doc.get('category_prob', 0)}")
        print(f"  摘要: {doc.get('summary', '')}")
        kw = ", ".join(doc.get("keywords", []))
        if kw:
            print(f"  关键词: {kw}")
        print(self.SEPARATOR)

    def show_keywords(
        self, keywords: List[Dict[str, Any]], category: str
    ):
        """
        显示类别关键词画像。

        Args:
            keywords: get_category_keywords() 的返回值。
            category: 类别英文名。
        """
        print("\n" + self.SEPARATOR)
        print(f"  类别关键词画像 - {category}")
        print(self.SEPARATOR)
        if not keywords:
            print("  (无关键词数据)")
            print(self.SEPARATOR)
            return

        # 分列显示
        for i, item in enumerate(keywords, 1):
            word = item["word"]
            score = item.get("avg_score", 0)
            print(f"  {i:<4} {word:<12} avg_score: {score:.4f}")
            if i % 20 == 0 and i < len(keywords):
                print(self.DIVIDER)
        print(self.SEPARATOR)

    def show_navigation_prompt(self):
        """显示交互式导航提示信息。"""
        print()
        print("  ┌─ 操作提示 ──────────────────────────────┐")
        print("  │ n         下一页                        │")
        print("  │ p         上一页                        │")
        print("  │ v <id>    查看文档详情                  │")
        print("  │ k         查看类别Top50关键词           │")
        print("  │ s <词>    在类别内搜索                  │")
        print("  │ q         返回类别列表                  │")
        print("  │ exit      退出系统                      │")
        print("  └─────────────────────────────────────────┘")
        print(end="  > ")


# ============================================================================
# EvaluationModule：评测模块
# ============================================================================

class EvaluationModule:
    """导航系统评测模块。"""

    def evaluate(
        self, navigator: CategoryNavigator
    ) -> Dict[str, Any]:
        """
        计算导航系统评测指标。

        Args:
            navigator: CategoryNavigator 实例。

        Returns:
            评测结果字典。
        """
        report: Dict[str, Any] = OrderedDict()
        categories = navigator.list_categories()

        # 各类别文档覆盖数
        category_doc_count = {}
        for cat in categories:
            category_doc_count[cat["en"]] = cat["doc_count"]
        report["category_doc_count"] = category_doc_count

        # 总文档数
        total = sum(cat["doc_count"] for cat in categories)
        report["total_documents"] = total

        # 各类别Top5关键词
        category_keywords_top5 = {}
        for en_name in navigator.config.CATEGORIES:
            profiles = navigator.category_profiles.get(en_name, [])
            category_keywords_top5[en_name] = [
                p["word"] for p in profiles[:5]
            ]
        report["category_keywords_top5"] = category_keywords_top5

        # 平均概率
        all_probs = []
        for cat_info in categories:
            en = cat_info["en"]
            doc_ids = navigator.category_index.get(en, [])
            for did in doc_ids:
                prob = navigator.doc_categories.get(
                    did, {}
                ).get("probability", 0.0)
                all_probs.append(prob)
        avg_prob = (
            round(sum(all_probs) / len(all_probs), 4) if all_probs else 0.0
        )
        report["average_probability"] = avg_prob

        # 平均摘要长度（抽样前2000篇）
        summary_lengths = []
        sampled = 0
        for cat_info in categories:
            en = cat_info["en"]
            doc_ids = navigator.category_index.get(en, [])
            for did in doc_ids[:500]:  # 每类最多500
                if sampled >= 2000:
                    break
                summary = navigator.get_doc_summary(
                    did, navigator.config.CATEGORY_NAV_SUMMARY_MAX_LEN
                )
                summary_lengths.append(len(summary))
                sampled += 1
            if sampled >= 2000:
                break
        avg_summary_len = (
            round(sum(summary_lengths) / len(summary_lengths), 1)
            if summary_lengths else 0
        )
        report["average_summary_length"] = avg_summary_len

        # 类别覆盖率（有文档的类别 / 总类别）
        valid_categories = sum(
            1 for cat in categories if cat["doc_count"] > 0
        )
        total_categories = len(categories)
        report["category_coverage"] = round(
            valid_categories / total_categories, 4
        ) if total_categories > 0 else 0.0

        # 文档访问完整性（各类中概率 > 0.5 的文档占比）
        prob_gt_half_total = 0
        prob_total = 0
        for cat_info in categories:
            en = cat_info["en"]
            doc_ids = navigator.category_index.get(en, [])
            for did in doc_ids:
                prob = navigator.doc_categories.get(
                    did, {}
                ).get("probability", 0.0)
                prob_total += 1
                if prob > 0.5:
                    prob_gt_half_total += 1
        report["doc_access_integrity"] = round(
            prob_gt_half_total / prob_total, 4
        ) if prob_total > 0 else 0.0

        return report

    def save_report(
        self, report: Dict[str, Any], path: str
    ):
        """
        保存评测报告到JSON文件。

        Args:
            report: evaluate() 返回的评测结果。
            path: 输出文件路径。
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info("评测报告已保存至: %s", path)
