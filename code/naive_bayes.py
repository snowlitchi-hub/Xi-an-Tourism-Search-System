# -*- coding: utf-8 -*-
"""
朴素贝叶斯分类器模块 - 西安市旅游智能检索系统（第五阶段A）

实现Multinomial Naive Bayes文本分类器，支持：
- 拉普拉斯平滑
- 特征选择（按DF降序）
- 对数概率预测（避免下溢）
- 模型序列化
"""

import json
import logging
import os
import math
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter, defaultdict
from tqdm import tqdm

logger = logging.getLogger(__name__)


class NaiveBayesClassifier:
    """Multinomial Naive Bayes文本分类器。

    使用词频（TF）计数和拉普拉斯平滑进行训练和预测。
    通过对数概率空间避免浮点下溢。

    Attributes:
        alpha: 拉普拉斯平滑参数
        max_features: 最大特征数（按DF降序选择）
        feature_vocabulary: 特征词表（有序列表）
        classes: 类别列表
        prior_probs: 先验概率 P(c)
        conditional_probs: 条件概率 P(w|c)
        class_counts: 每类文档数
        feature_df: 特征文档频率（用于特征选择）
    """

    def __init__(self, alpha: float = 1.0, max_features: int = 3000):
        """初始化朴素贝叶斯分类器。

        Args:
            alpha: 拉普拉斯平滑参数，默认1.0
            max_features: 最大特征数，默认3000
        """
        self.alpha = alpha
        self.max_features = max_features
        self.feature_vocabulary: List[str] = []
        self.classes: List[str] = []
        self.prior_probs: Dict[str, float] = {}
        self.conditional_probs: Dict[str, Dict[str, float]] = {}
        self.class_counts: Dict[str, int] = {}
        self.feature_df: Dict[str, int] = {}
        self._vocab_size: int = 0

    def _select_features(self, tokens_list: List[List[str]],
                         labels: List[str]) -> List[str]:
        """按文档频率（DF）降序选择特征词。

        统计每个词在各类别文档中出现的文档频率，
        按总DF降序排列，取前max_features个。

        Args:
            tokens_list: 分词后的文档列表
            labels: 对应的标签列表

        Returns:
            特征词表（按DF降序排列）
        """
        logger.info(f"选择特征词（max_features={self.max_features}）...")

        # 统计每个词的文档频率
        df_counter: Dict[str, int] = defaultdict(int)
        for tokens in tqdm(tokens_list, desc="计算文档频率"):
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df_counter[token] += 1

        self.feature_df = dict(df_counter)

        # 按DF降序排列取TopK
        sorted_features = sorted(df_counter.items(),
                                 key=lambda x: x[1], reverse=True)
        selected = [word for word, df in sorted_features[:self.max_features]]

        logger.info(f"特征词选择完成: {len(selected)}个词 "
                    f"(DF范围: {sorted_features[0][1] if selected else 0} - "
                    f"{sorted_features[min(len(sorted_features), self.max_features) - 1][1] if selected and self.max_features <= len(sorted_features) else 0})")
        return selected

    def fit(self, tokens_list: List[List[str]], labels: List[str]) -> "NaiveBayesClassifier":
        """训练Multinomial Naive Bayes模型。

        步骤：
        1. 特征选择（按DF降序取Top max_features）
        2. 计算先验概率 P(c) = (count(c) + alpha) / (N + C * alpha)
        3. 计算条件概率 P(w|c) = (count(w,c) + alpha) / (total_words_in_c + V * alpha)

        Args:
            tokens_list: 分词后的文档列表
            labels: 对应的标签列表

        Returns:
            self（训练后的分类器）

        Raises:
            ValueError: 输入数据为空或长度不匹配
        """
        if not tokens_list or not labels:
            raise ValueError("训练数据不能为空")
        if len(tokens_list) != len(labels):
            raise ValueError(f"文档数({len(tokens_list)})与标签数({len(labels)})不匹配")

        total_docs = len(tokens_list)
        logger.info(f"开始训练朴素贝叶斯模型，文档数={total_docs}...")

        # 1. 特征选择
        self.feature_vocabulary = self._select_features(tokens_list, labels)
        self._vocab_size = len(self.feature_vocabulary)
        feature_set = set(self.feature_vocabulary)

        # 2. 统计各类信息
        self.classes = sorted(set(labels))
        class_doc_counts: Dict[str, int] = defaultdict(int)
        class_word_counts: Dict[str, Counter] = defaultdict(Counter)

        for tokens, label in tqdm(zip(tokens_list, labels),
                                  desc="统计词频", total=total_docs):
            class_doc_counts[label] += 1
            # 只统计特征词表中的词
            for token in tokens:
                if token in feature_set:
                    class_word_counts[label][token] += 1

        self.class_counts = dict(class_doc_counts)

        # 3. 计算先验概率 P(c) = (count(c) + alpha) / (N + C * alpha)
        C = len(self.classes)
        self.prior_probs = {}
        for cls in self.classes:
            count_c = class_doc_counts[cls]
            self.prior_probs[cls] = (count_c + self.alpha) / (total_docs + C * self.alpha)

        # 4. 计算条件概率 P(w|c) = (count(w,c) + alpha) / (total_words_in_c + V * alpha)
        self.conditional_probs = {}
        for cls in self.classes:
            total_words_in_c = sum(class_word_counts[cls].values())
            self.conditional_probs[cls] = {}
            denom = total_words_in_c + self._vocab_size * self.alpha
            for word in self.feature_vocabulary:
                count_w_c = class_word_counts[cls].get(word, 0)
                prob = (count_w_c + self.alpha) / denom
                self.conditional_probs[cls][word] = prob

        logger.info("模型训练完成:")
        logger.info(f"  类别数: {C}")
        logger.info(f"  特征词数: {self._vocab_size}")
        logger.info(f"  类别分布: {dict(class_doc_counts)}")

        return self

    def predict_proba(self, tokens: List[str]) -> Dict[str, float]:
        """预测单个文档属于每个类别的概率。

        使用对数概率求和避免下溢：
        log P(c|d) = log P(c) + Σ log P(w|c)

        然后对log概率进行softmax得到归一化概率。

        Args:
            tokens: 分词列表

        Returns:
            类别到概率的映射字典
        """
        if not self.classes:
            raise ValueError("模型尚未训练，请先调用fit()")

        # 计算每个类别的对数后验概率
        log_probs = {}
        for cls in self.classes:
            log_prob = math.log(self.prior_probs[cls])
            for token in tokens:
                if token in self.conditional_probs[cls]:
                    log_prob += math.log(self.conditional_probs[cls][token])
                # 如果词不在条件概率中（即不在特征词表中），跳过
            log_probs[cls] = log_prob

        # Softmax将log概率转换为归一化概率
        max_log = max(log_probs.values())
        exp_probs = {}
        for cls, lp in log_probs.items():
            exp_probs[cls] = math.exp(lp - max_log)

        total = sum(exp_probs.values())
        probs = {}
        for cls, ep in exp_probs.items():
            probs[cls] = round(ep / total, 6)

        return probs

    def predict(self, tokens: List[str]) -> str:
        """预测单个文档的类别。

        Args:
            tokens: 分词列表

        Returns:
            预测的类别标签
        """
        probs = self.predict_proba(tokens)
        return max(probs, key=probs.get)

    def predict_all(self, tokens_list: List[List[str]]) -> List[str]:
        """批量预测多个文档的类别。

        Args:
            tokens_list: 分词后的文档列表

        Returns:
            预测的类别标签列表
        """
        predictions = []
        for tokens in tqdm(tokens_list, desc="批量预测"):
            predictions.append(self.predict(tokens))
        return predictions

    def predict_all_with_proba(
        self, tokens_list: List[List[str]]
    ) -> List[Dict[str, Any]]:
        """批量预测并返回带概率的完整结果。

        Args:
            tokens_list: 分词后的文档列表

        Returns:
            每项为 {"category": str, "probability": float, "probabilities": Dict}
        """
        results = []
        for tokens in tqdm(tokens_list, desc="批量预测(含概率)"):
            probs = self.predict_proba(tokens)
            category = max(probs, key=probs.get)
            results.append({
                "category": category,
                "probability": probs[category],
                "probabilities": probs
            })
        return results

    def save_model(self, path: str) -> None:
        """保存模型参数到JSON文件。

        Args:
            path: 模型保存路径
        """
        model_data = {
            "alpha": self.alpha,
            "max_features": self.max_features,
            "feature_vocabulary": self.feature_vocabulary,
            "classes": self.classes,
            "prior_probs": self.prior_probs,
            "conditional_probs": self.conditional_probs,
            "class_counts": self.class_counts,
            "feature_df": self.feature_df
        }

        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)

        file_size = os.path.getsize(path)
        logger.info(f"模型已保存: {path} ({file_size} bytes)")

    def load_model(self, path: str) -> "NaiveBayesClassifier":
        """从JSON文件加载模型参数。

        Args:
            path: 模型文件路径

        Returns:
            self（加载后的分类器）

        Raises:
            FileNotFoundError: 文件不存在
            json.JSONDecodeError: JSON格式损坏
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"模型文件不存在: {path}")

        with open(path, "r", encoding="utf-8") as f:
            model_data = json.load(f)

        self.alpha = model_data["alpha"]
        self.max_features = model_data["max_features"]
        self.feature_vocabulary = model_data["feature_vocabulary"]
        self.classes = model_data["classes"]
        self.prior_probs = model_data["prior_probs"]
        self.conditional_probs = model_data["conditional_probs"]
        self.class_counts = model_data["class_counts"]
        self.feature_df = model_data.get("feature_df", {})
        self._vocab_size = len(self.feature_vocabulary)

        logger.info(f"模型已加载: {path}")
        logger.info(f"  类别数: {len(self.classes)}")
        logger.info(f"  特征词数: {self._vocab_size}")
        return self

    def save_feature_vocabulary(self, path: str) -> None:
        """保存特征词表到JSON文件。

        Args:
            path: 输出文件路径
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.feature_vocabulary, f, ensure_ascii=False, indent=2)
        logger.info(f"特征词表已保存: {path} ({len(self.feature_vocabulary)}个词)")

    def get_top_features_per_class(self, top_n: int = 50) -> Dict[str, List[str]]:
        """获取每个类别中条件概率最高的TopN特征词。

        Args:
            top_n: 每类返回的特征词数

        Returns:
            类别到特征词列表的映射字典
        """
        result = {}
        for cls in self.classes:
            if cls not in self.conditional_probs:
                continue
            sorted_features = sorted(
                self.conditional_probs[cls].items(),
                key=lambda x: x[1],
                reverse=True
            )
            result[cls] = [word for word, prob in sorted_features[:top_n]]
        return result
