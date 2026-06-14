# -*- coding: utf-8 -*-
"""
分类评测模块 - 西安市旅游智能检索系统（第五阶段A）

提供完整的文本分类评测功能，包括：
- 分层训练/测试集划分
- 精度、召回率、F1计算（每类和宏平均）
- 混淆矩阵
- 完整评测报告生成与保存
"""

import json
import logging
import os
import random
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict, Counter
from tqdm import tqdm

logger = logging.getLogger(__name__)


def train_test_split(
    tokens_list: List[List[str]],
    labels: List[str],
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[List[List[str]], List[str], List[List[str]], List[str]]:
    """分层抽样划分训练集和测试集。

    保持每个类别在训练集和测试集中的比例与原始数据一致。

    Args:
        tokens_list: 分词后的文档列表
        labels: 对应的标签列表
        test_size: 测试集比例（默认0.2）
        random_state: 随机种子（默认42）

    Returns:
        (X_train, y_train, X_test, y_test) 元组

    Raises:
        ValueError: 输入数据为空或长度不匹配
    """
    if not tokens_list or not labels:
        raise ValueError("输入数据不能为空")
    if len(tokens_list) != len(labels):
        raise ValueError(f"文档数({len(tokens_list)})与标签数({len(labels)})不匹配")

    # 按类别分组
    class_indices: Dict[str, List[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        class_indices[label].append(i)

    # 设置随机种子
    rng = random.Random(random_state)

    train_indices = []
    test_indices = []

    for cls, indices in class_indices.items():
        rng.shuffle(indices)
        n_test = max(1, round(len(indices) * test_size))
        # 确保每个类别至少有一个测试样本
        if len(indices) == 1:
            n_test = 1
            test_indices.extend(indices[:n_test])
            # 训练集为空的情况在后面会被检查
        else:
            test_indices.extend(indices[:n_test])
            train_indices.extend(indices[n_test:])

    # 如果某个类别的训练集为空，从测试集移一个样本到训练集
    train_labels = [labels[i] for i in train_indices]
    train_label_set = set(train_labels)
    all_classes = set(labels)

    for cls in all_classes:
        if cls not in train_label_set:
            # 从该类的测试集中移一个到训练集
            for i, idx in enumerate(test_indices):
                if labels[idx] == cls:
                    train_indices.append(idx)
                    test_indices.pop(i)
                    break

    X_train = [tokens_list[i] for i in train_indices]
    y_train = [labels[i] for i in train_indices]
    X_test = [tokens_list[i] for i in test_indices]
    y_test = [labels[i] for i in test_indices]

    logger.info(f"数据集划分完成:")
    logger.info(f"  训练集: {len(X_train)}篇")
    logger.info(f"  测试集: {len(X_test)}篇")
    logger.info(f"  训练集分布: {dict(Counter(y_train))}")
    logger.info(f"  测试集分布: {dict(Counter(y_test))}")

    return X_train, y_train, X_test, y_test


def confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
    classes: List[str]
) -> List[List[int]]:
    """计算混淆矩阵。

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        classes: 类别列表（有序）

    Returns:
        混淆矩阵（二维列表），matrix[i][j]表示真实类别i被预测为类别j的次数
    """
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    n = len(classes)
    matrix = [[0] * n for _ in range(n)]

    for true, pred in zip(y_true, y_pred):
        i = class_to_idx.get(true, -1)
        j = class_to_idx.get(pred, -1)
        if i >= 0 and j >= 0:
            matrix[i][j] += 1

    return matrix


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    classes: List[str]
) -> Dict[str, Any]:
    """计算分类评估指标。

    对每个类别计算precision、recall、f1，并计算macro平均。

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        classes: 类别列表

    Returns:
        评测结果字典，包含：
        {
            "accuracy": float,
            "macro_precision": float,
            "macro_recall": float,
            "macro_f1": float,
            "per_class": {
                "attraction": {"precision": float, "recall": float, "f1": float, "support": int},
                ...
            }
        }
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"真实标签数({len(y_true)})与预测标签数({len(y_pred)})不匹配")

    # 计算准确率
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / len(y_true) if len(y_true) > 0 else 0.0

    # 计算每个类别的指标
    per_class = {}
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0

    for cls in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        support = sum(1 for t in y_true if t == cls)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[cls] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support
        }

        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1

    n_classes = len(classes)
    macro_precision = macro_precision / n_classes if n_classes > 0 else 0.0
    macro_recall = macro_recall / n_classes if n_classes > 0 else 0.0
    macro_f1 = macro_f1 / n_classes if n_classes > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class
    }


def classification_report(
    y_true: List[str],
    y_pred: List[str],
    classes: List[str],
    train_size: int = 0,
    test_size: int = 0
) -> Dict[str, Any]:
    """生成完整的分类评测报告。

    Args:
        y_true: 真实标签列表
        y_pred: 预测标签列表
        classes: 类别列表
        train_size: 训练集大小（可选）
        test_size: 测试集大小（可选）

    Returns:
        完整的评测报告字典
    """
    metrics = compute_metrics(y_true, y_pred, classes)
    cm = confusion_matrix(y_true, y_pred, classes)

    report = {
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "per_class": metrics["per_class"],
        "confusion_matrix": cm,
        "classes": classes,
        "train_size": train_size,
        "test_size": test_size,
        "total_predictions": len(y_pred),
        "correct_predictions": sum(1 for t, p in zip(y_true, y_pred) if t == p)
    }

    logger.info(f"分类评测结果:")
    logger.info(f"  Accuracy: {report['accuracy']:.4f}")
    logger.info(f"  Macro F1: {report['macro_f1']:.4f}")
    logger.info(f"  Macro Precision: {report['macro_precision']:.4f}")
    logger.info(f"  Macro Recall: {report['macro_recall']:.4f}")

    # 打印混淆矩阵
    logger.info("  混淆矩阵:")
    header = "      " + "  ".join(f"{c[:8]:>8}" for c in classes)
    logger.info(f"  {header}")
    for i, cls in enumerate(classes):
        row = f"  {cls[:8]:>8}" + "".join(f"{cm[i][j]:>8}" for j in range(len(classes)))
        logger.info(row)

    return report


def save_report(report: Dict[str, Any], path: str) -> None:
    """保存评测报告到JSON文件。

    Args:
        report: 评测报告字典
        path: 输出文件路径
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"评测报告已保存: {path}")


def evaluate(
    model: Any,
    X_test: List[List[str]],
    y_test: List[str],
    classes: List[str],
    train_size: int = 0,
    test_size: int = 0
) -> Dict[str, Any]:
    """对模型进行完整的评测。

    Args:
        model: 已训练的模型（须有predict方法）
        X_test: 测试集文档
        y_test: 测试集标签
        classes: 类别列表
        train_size: 训练集大小
        test_size: 测试集大小

    Returns:
        评测报告字典
    """
    logger.info("开始评测...")
    y_pred = []

    for tokens in tqdm(X_test, desc="评测"):
        try:
            pred = model.predict(tokens)
            y_pred.append(pred)
        except Exception as e:
            logger.error(f"预测出错: {e}")
            y_pred.append("uncertain")

    report = classification_report(y_test, y_pred, classes, train_size, test_size)
    return report
