# -*- coding: utf-8 -*-
"""
第五阶段B：分类目录导航检索系统 - 主入口

提供交互式 CLI 导航体验，支持按类别浏览文档、查看关键词画像、
文档详情查看、类别内搜索等功能。退出时自动生成所有输出文件。

用法:
    python run_category_navigation.py
"""

import json
import logging
import os
import sys
import time
from typing import Any, Dict, List

import tqdm

# 将项目根目录加入 sys.path，确保 config 可以被正确导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from category_navigation import (
    CategoryNavigator,
    DisplayManager,
    EvaluationModule,
)

# ============================================================================
# 日志配置
# ============================================================================

def setup_logging():
    """配置日志系统：同时输出到控制台和文件。"""
    os.makedirs(config.LOG_DIR, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    # 控制台 Handler（INFO 级别）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_fmt = logging.Formatter(
        "[%(levelname)s] %(message)s"
    )
    console_handler.setFormatter(console_fmt)

    # 文件 Handler（DEBUG 级别）
    file_handler = logging.FileHandler(
        config.CATEGORY_NAV_LOG_FILE, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_fmt)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


logger = logging.getLogger(__name__)


# ============================================================================
# 输出文件生成
# ============================================================================

def build_category_nav_docs(
    navigator: CategoryNavigator, top_n: int = 20
) -> Dict[str, Any]:
    """
    生成 category_nav_docs.json：每个类别 Top20 热门文档。

    Args:
        navigator: CategoryNavigator 实例。
        top_n: 每个类别取前 N 篇（默认20）。

    Returns:
        格式如需求文档定义的字典。
    """
    output = {}
    for en_name in config.CATEGORIES:
        result = navigator.get_docs_by_category(en_name, page=1, page_size=top_n)
        docs_for_output = []
        for doc in result["docs"]:
            docs_for_output.append({
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "summary": doc["summary"],
                "keywords": doc["keywords"],
                "category_prob": doc["category_prob"],
            })
        output[en_name] = {
            "total_docs": result["total"],
            "docs": docs_for_output,
        }
    return output


def build_category_nav_keywords(
    navigator: CategoryNavigator, top_n: int = 50
) -> Dict[str, List[Dict[str, Any]]]:
    """
    生成 category_nav_keywords.json：每个类别 Top50 关键词。

    Args:
        navigator: CategoryNavigator 实例。
        top_n: 关键词数量（默认50）。

    Returns:
        {"attraction": [{"word": str, "avg_score": float}, ...], ...}
    """
    output = {}
    for en_name in config.CATEGORIES:
        output[en_name] = navigator.get_category_keywords(en_name, top_n=top_n)
    return output


def build_category_nav_summary(
    navigator: CategoryNavigator
) -> Dict[str, Any]:
    """
    生成 category_nav_summary.json：文档摘要（含高亮关键词）。

    Returns:
        {"doc_id_1": {"title": str, "summary": str, "highlighted_summary": str,
                       "keywords": [str]}, ...}
    """
    output = {}
    # 遍历所有类别中的文档
    for en_name in config.CATEGORIES:
        doc_ids = navigator.category_index.get(en_name, [])
        for doc_id in tqdm.tqdm(
            doc_ids, desc=f"生成摘要 [{en_name}]", unit="篇"
        ):
            title = navigator._get_doc_title(doc_id)
            summary = navigator.get_doc_summary(
                doc_id, config.CATEGORY_NAV_SUMMARY_MAX_LEN
            )
            kw_list = navigator._get_doc_keywords(doc_id, top_n=5)
            highlighted = navigator.highlight_keywords(summary, kw_list)

            output[f"doc_{doc_id}"] = {
                "title": title,
                "summary": summary,
                "highlighted_summary": highlighted,
                "keywords": kw_list,
            }
    return output


def save_json(data: Any, path: str):
    """将数据保存为UTF-8 JSON文件，自动创建目录。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("已保存: %s", path)


# ============================================================================
# CLI 交互式导航
# ============================================================================

def run_interactive_navigation(navigator: CategoryNavigator):
    """
    运行交互式分类目录导航。

    流程:
        1. 显示欢迎信息和类别列表
        2. 用户选择类别（输入数字1-6或类别名）
        3. 显示该类别的文档列表（分页）
        4. 支持操作: n/p/v <id>/k/s <词>/q/exit
        5. 退出时生成所有输出文件
    """
    display = DisplayManager()

    # 建立英文名到中文名的映射
    en_to_cn = dict(zip(config.CATEGORIES, config.CATEGORY_LABELS_CN))
    # 支持数字和英文名选择
    category_list = navigator.list_categories()

    print("\n" + "=" * 55)
    print("  欢迎使用西安旅游信息分类目录导航系统")
    print("  Category Navigation System for Xi'an Tourism")
    print("=" * 55)

    # 当前导航状态
    current_category: str = ""  # 当前类别的英文名
    current_page: int = 1       # 当前页码

    while True:
        # --- 类别选择阶段 ---
        if not current_category:
            display.show_category_list(category_list)
            print("  请输入类别编号(1-6)、英文名或类别中文名")
            print("  输入 'exit' 退出系统")
            print(end="  > ")
            try:
                choice = input().strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if choice.lower() in ("exit", "quit", "q"):
                break

            if not choice:
                continue

            # 解析用户输入
            selected_en = _resolve_category_choice(
                choice, category_list, en_to_cn
            )
            if selected_en is None:
                print("  无效选择，请重新输入")
                continue

            current_category = selected_en
            current_page = 1

        # --- 文档浏览阶段 ---
        cn_name = en_to_cn.get(current_category, current_category)
        result = navigator.get_docs_by_category(
            current_category,
            page=current_page,
            page_size=config.CATEGORY_NAV_PAGE_SIZE,
        )

        display.show_doc_list(
            result, current_page,
            config.CATEGORY_NAV_PAGE_SIZE,
            cn_name, current_category,
        )

        while current_category:
            display.show_navigation_prompt()
            try:
                cmd = input().strip()
            except (EOFError, KeyboardInterrupt):
                print()
                current_category = ""
                break

            if not cmd:
                continue

            cmd_lower = cmd.lower()

            # --- 退出系统 ---
            if cmd_lower == "exit":
                current_category = ""
                return  # 直接结束

            # --- 返回类别列表 ---
            if cmd_lower == "q":
                current_category = ""
                current_page = 1
                break

            # --- 下一页 ---
            if cmd_lower == "n":
                total_pages = result["total_pages"]
                if current_page < total_pages:
                    current_page += 1
                    result = navigator.get_docs_by_category(
                        current_category,
                        page=current_page,
                        page_size=config.CATEGORY_NAV_PAGE_SIZE,
                    )
                    display.show_doc_list(
                        result, current_page,
                        config.CATEGORY_NAV_PAGE_SIZE,
                        cn_name, current_category,
                    )
                else:
                    print("  已到最后一页")
                continue

            # --- 上一页 ---
            if cmd_lower == "p":
                if current_page > 1:
                    current_page -= 1
                    result = navigator.get_docs_by_category(
                        current_category,
                        page=current_page,
                        page_size=config.CATEGORY_NAV_PAGE_SIZE,
                    )
                    display.show_doc_list(
                        result, current_page,
                        config.CATEGORY_NAV_PAGE_SIZE,
                        cn_name, current_category,
                    )
                else:
                    print("  已到第一页")
                continue

            # --- 查看类别关键词 ---
            if cmd_lower == "k":
                keywords = navigator.get_category_keywords(
                    current_category, top_n=50
                )
                display.show_keywords(keywords, current_category)
                continue

            # --- 查看文档详情 ---
            if cmd_lower.startswith("v "):
                parts = cmd.split(maxsplit=1)
                if len(parts) == 2 and parts[1].isdigit():
                    doc_id = int(parts[1])
                    _show_doc_detail(navigator, display, doc_id)
                else:
                    print("  用法: v <文档ID>")
                continue

            # --- 类别内搜索 ---
            if cmd_lower.startswith("s "):
                query = cmd[2:].strip()
                if query:
                    _search_in_category(
                        navigator, display, current_category, query
                    )
                else:
                    print("  用法: s <搜索关键词>")
                continue

            print(f"  未知命令: {cmd}")


def _resolve_category_choice(
    choice: str,
    category_list: List[Dict[str, Any]],
    en_to_cn: Dict[str, str],
) -> str:
    """
    解析用户输入的类别选择。

    Args:
        choice: 用户输入（数字、英文名或中文名）。
        category_list: list_categories() 的结果。
        en_to_cn: 英文名到中文名的映射。

    Returns:
        类别英文名，如果无效则返回 None。
    """
    # 数字
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(category_list):
            return category_list[idx]["en"]
        return None

    # 英文名
    if choice in en_to_cn:
        return choice

    # 中文名
    cn_to_en = {v: k for k, v in en_to_cn.items()}
    if choice in cn_to_en:
        return cn_to_en[choice]

    return None


def _show_doc_detail(
    navigator: CategoryNavigator,
    display: DisplayManager,
    doc_id: int,
):
    """显示单篇文档详情。"""
    doc_info = navigator.cleaned_docs.get(doc_id)
    if doc_info is None:
        print(f"  文档 #{doc_id} 不存在")
        return

    # 获取文档分类信息
    cat_info = navigator.doc_categories.get(doc_id, {})
    category = cat_info.get("category", "unknown")
    prob = cat_info.get("probability", 0.0)

    # 获取摘要（带高亮）
    summary = navigator.get_doc_summary(
        doc_id, config.CATEGORY_NAV_SUMMARY_MAX_LEN
    )
    kw_list = navigator._get_doc_keywords(doc_id, top_n=5)
    highlighted_summary = navigator.highlight_keywords(summary, kw_list)

    title = navigator._get_doc_title(doc_id)
    doc = {
        "doc_id": doc_id,
        "title": title,
        "summary": highlighted_summary,
        "category_prob": round(prob, 4),
        "keywords": kw_list,
    }
    display.show_doc_detail(doc)


def _search_in_category(
    navigator: CategoryNavigator,
    display: DisplayManager,
    category: str,
    query: str,
):
    """在类别内搜索。"""
    results = navigator.search_in_category(category, query)
    if not results:
        print(f"  在类别 [{category}] 中未找到包含 \"{query}\" 的文档")
        return

    print(f"\n  在 [{category}] 中找到 {len(results)} 篇包含 \"{query}\" 的文档")
    print(display.DIVIDER)
    for i, doc in enumerate(results[:10], 1):  # 最多显示10条
        kw = ", ".join(doc["keywords"])
        print(f"  #{i} 文档 {doc['doc_id']} | 概率: {doc['category_prob']}")
        print(f"     标题: {doc['title']}")
        print(f"     摘要: {doc['summary']}")
        if kw:
            print(f"     关键词: {kw}")
        print(display.DIVIDER)
    if len(results) > 10:
        print(f"  ... 还有 {len(results) - 10} 条结果")


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主入口：加载数据 → 交互导航 → 生成输出文件。"""
    setup_logging()
    logger.info("=" * 55)
    logger.info("第五阶段B：分类目录导航检索系统启动")
    logger.info("=" * 55)

    # 确保输出目录存在
    os.makedirs(config.CATEGORY_NAV_DIR, exist_ok=True)

    # 1. 加载数据
    logger.info("正在加载导航数据...")
    try:
        navigator = CategoryNavigator(config)
        logger.info("数据加载完成。共 %d 篇文档", len(navigator.doc_categories))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error("数据加载失败: %s", e)
        sys.exit(1)

    # 2. 交互式导航
    logger.info("进入交互式导航模式...")
    try:
        run_interactive_navigation(navigator)
    except Exception as e:
        logger.error("导航过程出错: %s", e, exc_info=True)

    # 3. 生成输出文件
    logger.info("正在生成输出文件...")

    # 3a. category_nav_docs.json
    logger.info("生成 category_nav_docs.json...")
    nav_docs = build_category_nav_docs(
        navigator, top_n=config.CATEGORY_NAV_TOP_N
    )
    save_json(nav_docs, config.CATEGORY_NAV_DOCS)

    # 3b. category_nav_keywords.json
    logger.info("生成 category_nav_keywords.json...")
    nav_keywords = build_category_nav_keywords(navigator, top_n=50)
    save_json(nav_keywords, config.CATEGORY_NAV_KEYWORDS)

    # 3c. category_nav_summary.json（含高亮关键词）
    logger.info("生成 category_nav_summary.json...")
    nav_summary = build_category_nav_summary(navigator)
    save_json(nav_summary, config.CATEGORY_NAV_SUMMARY)

    # 3d. 评测报告
    logger.info("生成评测报告...")
    evaluator = EvaluationModule()
    evaluation_report = evaluator.evaluate(navigator)
    evaluator.save_report(
        evaluation_report, config.CATEGORY_NAV_EVALUATION
    )

    # 4. 打印评测摘要
    logger.info("-" * 40)
    logger.info("导航系统评测摘要")
    logger.info("-" * 40)
    logger.info("总文档数: %d", evaluation_report["total_documents"])
    logger.info("平均分类概率: %.4f", evaluation_report["average_probability"])
    logger.info("平均摘要长度: %.1f 字", evaluation_report["average_summary_length"])
    logger.info("类别覆盖率: %.2f%%", evaluation_report["category_coverage"] * 100)
    logger.info(
        "文档访问完整性: %.2f%%",
        evaluation_report["doc_access_integrity"] * 100,
    )
    logger.info("-" * 40)
    for en_name, count in evaluation_report["category_doc_count"].items():
        logger.info("  %s: %d 篇", en_name, count)

    logger.info("所有输出文件已保存至: %s", config.CATEGORY_NAV_DIR)
    logger.info("导航系统运行完毕。")


if __name__ == "__main__":
    main()
