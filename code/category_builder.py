# -*- coding: utf-8 -*-
"""
弱监督伪标签构建模块 - 西安市旅游智能检索系统（第五阶段A）

基于种子词匹配和TF归一化，为每篇文档自动标注类别伪标签。
支持6个类别：attraction, food, hotel, transport, shopping, guide。
"""

import json
import logging
import os
from typing import List, Dict, Any, Optional
from collections import defaultdict
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ==================== 种子词定义 ====================
SEED_WORDS = {
    "attraction": [
        "兵马俑", "华清池", "华山", "大雁塔", "钟楼", "鼓楼", "回民街",
        "大唐不夜城", "陕西历史博物馆", "西安城墙", "大明宫", "碑林",
        "大唐芙蓉园", "青龙寺", "小雁塔", "兴庆宫", "曲江", "世博园",
        "秦岭", "骊山", "翠华山", "壶口瀑布", "法门寺", "乾陵", "昭陵",
        "古城", "景区", "景点", "公园", "遗址", "博物馆", "寺庙", "佛塔"
    ],
    "food": [
        "肉夹馍", "凉皮", "羊肉泡馍", "biangbiang面", "油泼面", "臊子面",
        "泡馍", "葫芦头", "甑糕", "柿子饼", "灌汤包", "胡辣汤", "酸梅汤",
        "冰峰", "回民街", "美食", "小吃", "餐厅", "饭店", "餐饮", "美味",
        "好吃", "味道", "排队", "特色菜", "招牌", "口味", "舌尖"
    ],
    "hotel": [
        "酒店", "住宿", "民宿", "宾馆", "客栈", "青旅", "公寓", "入住",
        "房间", "客房", "预订", "退房", "钟点房", "标间", "大床房",
        "套房", "豪华", "舒适", "干净", "服务", "前台", "WiFi", "暖气",
        "空调", "住", "旅馆", "住宿推荐", "附近住宿"
    ],
    "transport": [
        "公交", "地铁", "机场", "高铁", "火车站", "大巴", "出租车",
        "滴滴", "打车", "自驾", "骑行", "步行", "交通", "路线", "路",
        "号线", "班车", "索道", "缆车", "摆渡车", "接机", "送机",
        "航班", "车票", "票价", "时刻表", "首末班", "换乘", "交通路线"
    ],
    "shopping": [
        "商场", "特产", "纪念品", "伴手礼", "购物", "逛街",
        "超市", "商业街", "步行街", "市场", "工艺品", "剪纸", "皮影",
        "礼品", "手工艺品", "购物中心", "专卖店", "折扣",
        "采购", "丝绸", "玉器", "茶叶", "汉服", "香包",
        "文玩", "年画", "唐装", "景泰蓝"
    ],
    "guide": [
        "攻略", "路线", "行程", "推荐", "安排", "规划", "建议", "方案",
        "几日游", "一日游", "两日游", "三日游", "自由行", "跟团", "游玩",
        "游览", "参观", "体验", "打卡", "必去", "必看", "推荐路线",
        "游玩攻略", "旅游攻略", "行程安排", "怎么玩", "怎么去", "注意事项"
    ]
}


class CategoryBuilder:
    """弱监督伪标签构建器。

    基于种子词匹配，对每篇文档统计各类别种子词出现次数，
    经TF归一化后取最高分作为伪标签。

    Attributes:
        viterbi_path: Viterbi分词结果路径
        seed_words: 各类别种子词字典
        documents: 加载的分词结果列表
        pseudo_labels: 生成的伪标签列表
    """

    def __init__(self, viterbi_path: str):
        """初始化类别构建器。

        Args:
            viterbi_path: Viterbi分词结果JSON文件路径
        """
        self.viterbi_path = viterbi_path
        self.seed_words = SEED_WORDS
        self.categories = list(self.seed_words.keys())
        self.documents: List[Dict[str, Any]] = []
        self.pseudo_labels: List[Dict[str, Any]] = []

    def load_documents(self) -> List[Dict[str, Any]]:
        """加载Viterbi分词结果。

        Returns:
            文档列表，每项为 {"doc_id": int, "tokens": [str, ...]}

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式损坏
            ValueError: 数据格式错误
        """
        if not os.path.exists(self.viterbi_path):
            raise FileNotFoundError(f"分词结果文件不存在: {self.viterbi_path}")

        logger.info(f"加载分词结果: {self.viterbi_path}")
        with open(self.viterbi_path, "r", encoding="utf-8") as f:
            documents = json.load(f)

        if not isinstance(documents, list):
            raise ValueError("分词结果格式错误：应为JSON数组")

        if len(documents) == 0:
            raise ValueError("分词结果为空")

        self.documents = documents
        logger.info(f"加载完成: {len(documents)}篇文档")
        return documents

    def _compute_category_scores(self, tokens: List[str]) -> Dict[str, float]:
        """计算单篇文档的各类别TF归一化得分。

        对每类种子词，统计在tokens中出现的次数，
        然后除以该类种子词总数进行TF归一化。

        Args:
            tokens: 分词列表

        Returns:
            类别到归一化得分的映射字典
        """
        if not tokens:
            return {cat: 0.0 for cat in self.categories}

        # 统计每个词的出现次数
        token_counts = defaultdict(int)
        for t in tokens:
            token_counts[t] += 1

        scores = {}
        for category, seed_list in self.seed_words.items():
            # 统计该类种子词在文档中的出现次数
            matched_count = sum(token_counts.get(seed, 0) for seed in seed_list)
            # TF归一化：除以该类种子词总数
            if len(seed_list) > 0:
                scores[category] = matched_count / len(seed_list)
            else:
                scores[category] = 0.0

        return scores

    def build_pseudo_labels(self) -> List[Dict[str, Any]]:
        """构建所有文档的伪标签。

        对每篇文档：
        1. 计算各类别TF归一化得分
        2. 取最高分类别作为伪标签
        3. 如果所有类别得分为0，标记为"uncertain"
        4. 计算置信度 = 最高分 / 第二高分（如果第二高分为0则设为无穷大）

        Returns:
            伪标签列表，每项包含：
            {
                "doc_id": int,
                "label": str,
                "confidence": float,
                "scores": Dict[str, float]
            }
        """
        if not self.documents:
            raise ValueError("请先调用load_documents()加载数据")

        logger.info("构建弱监督伪标签...")
        self.pseudo_labels = []

        for doc in tqdm(self.documents, desc="构建伪标签"):
            doc_id = doc.get("doc_id", 0)
            tokens = doc.get("tokens", [])

            if not tokens:
                self.pseudo_labels.append({
                    "doc_id": doc_id,
                    "label": "uncertain",
                    "confidence": 0.0,
                    "scores": {cat: 0.0 for cat in self.categories}
                })
                continue

            scores = self._compute_category_scores(tokens)

            # 按得分降序排列
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)

            top_label = sorted_scores[0][0]
            top_score = sorted_scores[0][1]
            second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0

            # 如果最高分为0，标记为uncertain
            if top_score == 0.0:
                label = "uncertain"
                confidence = 0.0
            else:
                label = top_label
                # 置信度 = 最高分 / 第二高分
                if second_score > 0:
                    confidence = round(top_score / second_score, 4)
                else:
                    # 第二高分为0，说明只有一类有匹配，置信度很高
                    confidence = 999.0

            self.pseudo_labels.append({
                "doc_id": doc_id,
                "label": label,
                "confidence": confidence,
                "scores": scores
            })

        # 统计信息
        label_counts = defaultdict(int)
        for pl in self.pseudo_labels:
            label_counts[pl["label"]] += 1

        logger.info("伪标签分布：")
        for label, count in sorted(label_counts.items(), key=lambda x: x[1], reverse=True):
            logger.info(f"  {label}: {count}篇 ({count / len(self.pseudo_labels) * 100:.1f}%)")

        return self.pseudo_labels

    def get_labeled_data(self) -> tuple:
        """获取有标签的文档数据（排除uncertain）。

        Returns:
            (tokens_list, labels) 元组，仅包含有伪标签的文档
        """
        if not self.pseudo_labels:
            raise ValueError("请先调用build_pseudo_labels()构建伪标签")

        tokens_list = []
        labels = []
        label_map = {pl["doc_id"]: pl for pl in self.pseudo_labels}

        for doc in self.documents:
            doc_id = doc.get("doc_id", 0)
            if doc_id in label_map and label_map[doc_id]["label"] != "uncertain":
                tokens_list.append(doc.get("tokens", []))
                labels.append(label_map[doc_id]["label"])

        logger.info(f"有标签文档: {len(tokens_list)}篇 (排除uncertain: "
                    f"{len(self.pseudo_labels) - len(tokens_list)}篇)")
        return tokens_list, labels

    def save_pseudo_labels(self, output_path: str) -> None:
        """保存伪标签到JSON文件。

        Args:
            output_path: 输出文件路径
        """
        if not self.pseudo_labels:
            raise ValueError("请先调用build_pseudo_labels()构建伪标签")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.pseudo_labels, f, ensure_ascii=False, indent=2)
        logger.info(f"伪标签已保存: {output_path} ({len(self.pseudo_labels)}篇)")

    def save_pseudo_labels_stats(self, output_path: str) -> None:
        """保存伪标签统计信息。

        Args:
            output_path: 输出文件路径
        """
        if not self.pseudo_labels:
            raise ValueError("请先调用build_pseudo_labels()构建伪标签")

        label_counts = defaultdict(int)
        uncertain_count = 0
        confidence_scores = defaultdict(list)

        for pl in self.pseudo_labels:
            label_counts[pl["label"]] += 1
            if pl["label"] != "uncertain":
                confidence_scores[pl["label"]].append(pl["confidence"])
            else:
                uncertain_count += 1

        stats = {
            "total_documents": len(self.pseudo_labels),
            "labeled_documents": len(self.pseudo_labels) - uncertain_count,
            "uncertain_documents": uncertain_count,
            "label_distribution": dict(sorted(label_counts.items(),
                                              key=lambda x: x[1], reverse=True)),
            "average_confidence_by_category": {}
        }

        for cat, scores in confidence_scores.items():
            if scores:
                stats["average_confidence_by_category"][cat] = round(
                    sum(scores) / len(scores), 4
                )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        logger.info(f"伪标签统计已保存: {output_path}")
