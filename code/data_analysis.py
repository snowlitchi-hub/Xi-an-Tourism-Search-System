# -*- coding: utf-8 -*-
"""
主程序 - 西安市旅游智能检索系统
第一阶段：数据分析与预处理

功能：
    1. 数据加载（景区结构化数据 + 游客问答数据）
    2. 数据探索分析（EDA）
    3. 文本清洗
    4. 构建统一文档库
    5. 分词（jieba + 领域词典）
    6. 停用词过滤
    7. N-Gram统计（Unigram/Bigram/Trigram）
    8. 候选关键词池构建
    9. 输出统计报告
"""

import os
import sys
import csv
import json
import logging
from typing import List, Dict, Any, Optional
from collections import Counter
from datetime import datetime

from tqdm import tqdm

# 将code目录加入路径，确保config和utils可导入
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

import config
from utils import (
    detect_encoding, clean_text, load_stopwords, load_domain_words,
    init_jieba, tokenize, compute_text_statistics,
    compute_word_frequency, compute_document_frequency,
    compute_ngram_frequency, compute_domain_word_coverage,
    build_candidate_keywords, save_json
)

# ==================== 日志配置 ====================
def setup_logging():
    """配置日志系统，同时输出到文件和控制台。"""
    os.makedirs(config.LOG_DIR, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # 文件处理器
    fh = logging.FileHandler(config.LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    ))

    # 控制台处理器
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    ))

    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger


logger = logging.getLogger(__name__)


# ==================== 数据加载 ====================

def load_attraction_data() -> List[Dict[str, Any]]:
    """
    加载景区结构化数据（tupu_data8.csv）。

    处理：
    - 自动检测编码（utf-8-sig, utf-8, gbk, gb18030）
    - 去除BOM头
    - 处理空字段

    Returns:
        景区数据字典列表
    """
    file_path = config.ATTRACTION_CSV
    encoding = detect_encoding(file_path, config.ENCODINGS_TO_TRY)
    logger.info(f"加载景区数据: {file_path} (编码: {encoding})")

    records = []
    with open(file_path, "r", encoding=encoding) as f:
        reader = csv.reader(f)
        raw_header = next(reader)

        # 处理BOM头：第一列名可能是'\ufeff景点'或'\ufeff\ufeff景点'
        cleaned_header = []
        for col in raw_header:
            col = col.strip()
            # 去除所有BOM字符
            while col.startswith("\ufeff"):
                col = col[1:]
            cleaned_header.append(col)

        logger.info(f"景区CSV列名: {cleaned_header}")
        logger.info(f"景区CSV列数: {len(cleaned_header)}")

        # 验证列数
        expected_cols = len(config.ATTRACTION_COLUMNS)
        if len(cleaned_header) != expected_cols:
            logger.warning(
                f"列数不匹配: 实际{len(cleaned_header)}, 期望{expected_cols}"
            )

        # 建立列名到索引的映射
        col_index = {}
        for i, col in enumerate(cleaned_header):
            col_index[col] = i

        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            record = {}
            for col_name in config.ATTRACTION_COLUMNS:
                if col_name in col_index:
                    idx = col_index[col_name]
                    record[col_name] = row[idx].strip() if idx < len(row) else ""
                else:
                    record[col_name] = ""
            records.append(record)

    logger.info(f"加载景区记录: {len(records)} 条")
    return records


def load_qa_data() -> List[Dict[str, Any]]:
    """
    加载游客问答数据（QAlist_XC_WGG.csv）。

    处理：
    - 自动检测编码
    - 无表头行，第一行就是数据
    - 列0 = 问题，列1~40 = 回答

    Returns:
        问答数据字典列表，每项包含 question 和 answers 列表
    """
    file_path = config.QA_CSV
    encoding = detect_encoding(file_path, config.ENCODINGS_TO_TRY)
    logger.info(f"加载问答数据: {file_path} (编码: {encoding})")

    qa_records = []
    with open(file_path, "r", encoding=encoding) as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue

            # 列0：问题（可能带BOM头）
            question = row[0].strip()
            # 去除BOM头
            if question.startswith("\ufeff"):
                question = question[1:]
            question = question.strip()

            # 跳过依存句法标注行（包含制表符\t）
            if "\t" in question:
                continue

            # 列1~40：回答
            answers = []
            for i in range(1, min(41, len(row))):
                ans = row[i].strip()
                if ans:
                    answers.append(ans)

            if question or answers:
                qa_records.append({
                    "question": question,
                    "answers": answers
                })

    logger.info(f"加载问答记录: {len(qa_records)} 条")
    return qa_records


# ==================== 数据探索分析 (EDA) ====================

def explore_data(
    attraction_records: List[Dict[str, Any]],
    qa_records: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    执行数据探索分析（EDA），输出数据基本信息。

    Args:
        attraction_records: 景区数据
        qa_records: 问答数据

    Returns:
        EDA结果字典
    """
    logger.info("=" * 60)
    logger.info("开始数据探索分析 (EDA)")
    logger.info("=" * 60)

    # 1. 数据规模
    total_attractions = len(attraction_records)
    total_qa = len(qa_records)
    logger.info(f"景区数据: {total_attractions} 条记录, "
                f"{len(config.ATTRACTION_COLUMNS)} 个字段")
    logger.info(f"问答数据: {total_qa} 条记录, "
                f"1个问题 + 40个回答列")

    # 2. 缺失值统计
    missing_info = {"attraction": 0, "qa": 0}
    for rec in attraction_records:
        for col in config.ATTRACTION_TEXT_FIELDS:
            if not rec.get(col, ""):
                missing_info["attraction"] += 1

    for rec in qa_records:
        if not rec["question"]:
            missing_info["qa"] += 1
        for ans in rec["answers"]:
            if not ans:
                missing_info["qa"] += 1

    logger.info(f"景区数据缺失值: {missing_info['attraction']}")
    logger.info(f"问答数据缺失值: {missing_info['qa']}")

    # 3. 文本长度分析
    attraction_texts = []
    for rec in attraction_records:
        texts = [rec.get(f, "") for f in config.ATTRACTION_TEXT_FIELDS]
        combined = " ".join(t for t in texts if t)
        attraction_texts.append(combined)

    qa_texts = []
    for rec in qa_records:
        combined = rec["question"] + " " + " ".join(rec["answers"])
        qa_texts.append(combined)

    attraction_len_stats = compute_text_statistics(attraction_texts)
    qa_len_stats = compute_text_statistics(qa_texts)

    logger.info(f"景区文本长度统计: {attraction_len_stats}")
    logger.info(f"问答文本长度统计: {qa_len_stats}")

    eda_result = {
        "total_attractions": total_attractions,
        "total_qa": total_qa,
        "attraction_fields": len(config.ATTRACTION_COLUMNS),
        "qa_columns": 41,
        "missing_values": missing_info,
        "attraction_text_length": attraction_len_stats,
        "qa_text_length": qa_len_stats
    }

    return eda_result


# ==================== 构建统一文档库 ====================

def build_attraction_documents(
    records: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    将景区数据转换为统一文档格式。

    Args:
        records: 景区原始数据

    Returns:
        文档列表
    """
    documents = []
    for idx, rec in enumerate(records, start=1):
        # 构建内容：合并所有文本字段
        content_parts = []
        for field in config.ATTRACTION_TEXT_FIELDS:
            val = rec.get(field, "")
            if val:
                content_parts.append(val)
        content = " ".join(content_parts)

        # 清洗
        title = clean_text(rec.get("景点", ""))
        content = clean_text(content)

        if not content and not title:
            continue

        # 构建元数据（保留所有原始字段）
        metadata = {}
        for col in config.ATTRACTION_COLUMNS:
            if col != "景点":
                metadata[col] = rec.get(col, "")

        doc = {
            "doc_id": idx,
            "source": "attraction",
            "title": title,
            "content": content,
            "metadata": metadata
        }
        documents.append(doc)

    return documents


def build_qa_documents(
    records: List[Dict[str, Any]],
    start_id: int = 10001
) -> List[Dict[str, Any]]:
    """
    将问答数据转换为统一文档格式。

    每个问答对（问题+单个回答）生成一篇独立文档。

    Args:
        records: 问答原始数据
        start_id: 起始文档ID

    Returns:
        文档列表
    """
    documents = []
    doc_id = start_id

    for rec in records:
        question = clean_text(rec["question"])
        if not question:
            continue

        for ans_text in rec["answers"]:
            answer = clean_text(ans_text)
            if not answer:
                continue

            content = question + " " + answer

            doc = {
                "doc_id": doc_id,
                "source": "qa",
                "question": question,
                "answer": answer,
                "content": content,
                "metadata": {}
            }
            documents.append(doc)
            doc_id += 1

    return documents


def build_unified_document_library(
    attraction_records: List[Dict[str, Any]],
    qa_records: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """
    构建统一文档库：合并景区和问答文档。

    Args:
        attraction_records: 景区数据
        qa_records: 问答数据

    Returns:
        统一文档库列表
    """
    logger.info("=" * 60)
    logger.info("构建统一文档库")
    logger.info("=" * 60)

    attraction_docs = build_attraction_documents(attraction_records)
    logger.info(f"景区文档: {len(attraction_docs)} 篇")

    qa_docs = build_qa_documents(qa_records, start_id=config.QA_ID_OFFSET + 1)
    logger.info(f"问答文档: {len(qa_docs)} 篇")

    all_docs = attraction_docs + qa_docs
    logger.info(f"总文档数: {len(all_docs)} 篇")

    return all_docs


# ==================== 分词处理 ====================

def tokenize_documents(
    documents: List[Dict[str, Any]],
    stopwords_set: set
) -> List[Dict[str, Any]]:
    """
    对所有文档进行分词处理，生成分词结果。

    Args:
        documents: 统一文档库
        stopwords_set: 停用词集合

    Returns:
        分词结果列表，每项包含 doc_id 和 tokens
    """
    logger.info("=" * 60)
    logger.info("开始分词处理")
    logger.info("=" * 60)

    tokenized = []
    for doc in tqdm(documents, desc="分词进度"):
        content = doc.get("content", "")
        if not content:
            tokenized.append({
                "doc_id": doc["doc_id"],
                "tokens": []
            })
            continue

        tokens = tokenize(content, stopwords_set)
        tokenized.append({
            "doc_id": doc["doc_id"],
            "tokens": tokens
        })

    logger.info(f"分词完成: {len(tokenized)} 篇文档")

    # 统计词表大小
    all_tokens = set()
    for item in tokenized:
        all_tokens.update(item["tokens"])
    logger.info(f"总词表大小（去重后）: {len(all_tokens)}")

    return tokenized


# ==================== N-Gram统计 ====================

def compute_ngram_statistics(
    tokenized_docs: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    计算N-Gram统计（Unigram/Bigram/Trigram）。

    Args:
        tokenized_docs: 分词后的文档列表

    Returns:
        N-Gram统计结果
    """
    logger.info("=" * 60)
    logger.info("计算N-Gram统计")
    logger.info("=" * 60)

    # 提取所有文档的tokens列表
    all_tokens = [item["tokens"] for item in tokenized_docs]

    # Unigram
    logger.info("计算Unigram...")
    unigram_freq, unigram_df = compute_ngram_frequency(all_tokens, 1)

    # Bigram
    logger.info("计算Bigram...")
    bigram_freq, bigram_df = compute_ngram_frequency(all_tokens, 2)

    # Trigram
    logger.info("计算Trigram...")
    trigram_freq, trigram_df = compute_ngram_frequency(all_tokens, 3)

    # 转换为可序列化格式
    def counter_to_dict(c: Counter) -> Dict[str, int]:
        return {k: v for k, v in c.items()}

    # 只保留Top N
    top_unigram = config.TOP_UNIGRAM
    top_bigram = config.TOP_BIGRAM
    top_trigram = config.TOP_TRIGRAM

    result = {
        "unigram": {
            word: {"freq": unigram_freq[word], "df": unigram_df.get(word, 0)}
            for word, _ in unigram_freq.most_common(top_unigram)
        },
        "bigram": {
            ngram: {"freq": bigram_freq[ngram], "df": bigram_df.get(ngram, 0)}
            for ngram, _ in bigram_freq.most_common(top_bigram)
        },
        "trigram": {
            ngram: {"freq": trigram_freq[ngram], "df": trigram_df.get(ngram, 0)}
            for ngram, _ in trigram_freq.most_common(top_trigram)
        }
    }

    logger.info(f"Unigram: {len(result['unigram'])} 个")
    logger.info(f"Bigram: {len(result['bigram'])} 个")
    logger.info(f"Trigram: {len(result['trigram'])} 个")

    return result, (unigram_freq, unigram_df, bigram_freq, bigram_df,
                    trigram_freq, trigram_df)


# ==================== 高频词统计 ====================

def compute_top_words(
    tokenized_docs: List[Dict[str, Any]],
    top_n: int = 100
) -> List[Dict[str, Any]]:
    """
    统计高频词Top-N。

    Args:
        tokenized_docs: 分词后的文档列表
        top_n: 返回前N个高频词

    Returns:
        高频词列表 [{word, freq}, ...]
    """
    all_tokens = []
    for item in tokenized_docs:
        all_tokens.extend(item["tokens"])

    counter = Counter(all_tokens)
    top_words = [
        {"word": word, "freq": freq}
        for word, freq in counter.most_common(top_n)
    ]
    return top_words


# ==================== 主流程 ====================

def main():
    """主函数：编排所有数据分析与预处理步骤。"""
    # 设置日志
    global logger
    logger = setup_logging()

    logger.info("=" * 60)
    logger.info("西安市旅游智能检索系统 - 数据分析与预处理")
    logger.info(f"开始时间: {datetime.now()}")
    logger.info("=" * 60)

    # Step 1: 加载数据
    logger.info("\n" + "=" * 60)
    logger.info("Step 1: 加载数据")
    logger.info("=" * 60)

    logger.info("加载景区数据...")
    attraction_records = load_attraction_data()

    logger.info("加载问答数据...")
    qa_records = load_qa_data()

    # Step 2: 数据探索分析 (EDA)
    logger.info("\n" + "=" * 60)
    logger.info("Step 2: 数据探索分析 (EDA)")
    logger.info("=" * 60)

    eda_result = explore_data(attraction_records, qa_records)

    # Step 3: 文本清洗（在构建文档时执行）
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: 文本清洗（在构建统一文档库时执行）")
    logger.info("=" * 60)

    # Step 4: 构建统一文档库
    logger.info("\n" + "=" * 60)
    logger.info("Step 4: 构建统一文档库")
    logger.info("=" * 60)

    unified_docs = build_unified_document_library(
        attraction_records, qa_records
    )

    # 保存清洗后的文档
    logger.info("保存清洗后的文档...")
    save_json(unified_docs, config.CLEANED_DOCUMENTS)

    # Step 5 & 6: 加载词典 + 初始化分词
    logger.info("\n" + "=" * 60)
    logger.info("Step 5: 加载词典并初始化分词")
    logger.info("=" * 60)

    # 加载停用词表
    stopwords = load_stopwords(config.STOPWORDS_FILE, config.ENCODINGS_TO_TRY)
    logger.info(f"停用词数量: {len(stopwords)}")

    # 加载西安领域词
    domain_words = load_domain_words(
        config.DOMAIN_WORDS_FILE, config.ENCODINGS_TO_TRY
    )
    logger.info(f"领域词数量: {len(domain_words)}")

    # 初始化jieba
    init_jieba(config.DOMAIN_WORDS_FILE, config.ENCODINGS_TO_TRY)

    # Step 6: 分词和停用词过滤
    logger.info("\n" + "=" * 60)
    logger.info("Step 6: 分词与停用词过滤")
    logger.info("=" * 60)

    tokenized_docs = tokenize_documents(unified_docs, stopwords)

    # 保存分词结果
    logger.info("保存分词结果...")
    save_json(tokenized_docs, config.TOKENIZED_DOCUMENTS)

    # Step 7: N-Gram统计
    logger.info("\n" + "=" * 60)
    logger.info("Step 7: N-Gram统计")
    logger.info("=" * 60)

    ngram_result, ngram_counters = compute_ngram_statistics(tokenized_docs)
    unigram_freq, unigram_df, bigram_freq, bigram_df, trigram_freq, trigram_df = \
        ngram_counters

    # 保存N-Gram统计
    logger.info("保存N-Gram统计结果...")
    save_json(ngram_result, config.NGRAM_STATISTICS)

    # Step 8: 候选关键词池构建
    logger.info("\n" + "=" * 60)
    logger.info("Step 8: 候选关键词池构建")
    logger.info("=" * 60)

    candidates = build_candidate_keywords(
        unigram_freq=unigram_freq,
        unigram_df=unigram_df,
        bigram_freq=bigram_freq,
        bigram_df=bigram_df,
        trigram_freq=trigram_freq,
        trigram_df=trigram_df,
        domain_words=domain_words,
        top_unigram=config.CANDIDATE_TOP_UNIGRAM,
        top_bigram=config.CANDIDATE_TOP_BIGRAM,
        top_trigram=config.CANDIDATE_TOP_TRIGRAM
    )

    keyword_pool = {"candidate_keywords": candidates}
    logger.info(f"候选关键词池大小: {len(candidates)}")

    # 保存关键词池
    save_json(keyword_pool, config.KEYWORD_CANDIDATE_POOL)

    # Step 9: 输出统计报告
    logger.info("\n" + "=" * 60)
    logger.info("Step 9: 输出统计报告")
    logger.info("=" * 60)

    # 计算高频词
    top_words = compute_top_words(tokenized_docs, config.TOP_WORDS_COUNT)
    logger.info(f"Top-{config.TOP_WORDS_COUNT} 高频词:")
    for i, item in enumerate(top_words[:20], 1):
        logger.info(f"  {i}. {item['word']}: {item['freq']}")

    # 计算领域词覆盖率
    all_tokens_list = [item["tokens"] for item in tokenized_docs]
    coverage = compute_domain_word_coverage(all_tokens_list, domain_words)
    logger.info(f"领域词覆盖率: {coverage['appeared']}/{coverage['total']} "
                f"({coverage['ratio']:.2%})")

    # 计算词汇量
    vocab = set()
    for item in tokenized_docs:
        vocab.update(item["tokens"])

    # 构建统计报告
    statistics = {
        "total_documents": len(unified_docs),
        "attraction_documents": sum(
            1 for d in unified_docs if d["source"] == "attraction"
        ),
        "qa_documents": sum(
            1 for d in unified_docs if d["source"] == "qa"
        ),
        "avg_length": round(
            sum(len(d.get("content", "")) for d in unified_docs)
            / len(unified_docs), 2
        ) if unified_docs else 0.0,
        "vocabulary_size": len(vocab),
        "top_words": top_words,
        "domain_word_coverage": {
            "total": coverage["total"],
            "appeared": coverage["appeared"],
            "ratio": coverage["ratio"]
        },
        "ngram_size": {
            "unigram": len(ngram_result["unigram"]),
            "bigram": len(ngram_result["bigram"]),
            "trigram": len(ngram_result["trigram"])
        }
    }

    save_json(statistics, config.DOCUMENT_STATISTICS)

    # 打印最终摘要
    logger.info("\n" + "=" * 60)
    logger.info("数据分析与预处理完成！")
    logger.info("=" * 60)
    logger.info(f"总文档数: {statistics['total_documents']}")
    logger.info(f"  景区文档: {statistics['attraction_documents']}")
    logger.info(f"  问答文档: {statistics['qa_documents']}")
    logger.info(f"词汇量: {statistics['vocabulary_size']}")
    logger.info(f"领域词覆盖率: {coverage['ratio']:.2%}")
    logger.info(f"候选关键词池: {len(candidates)} 个")
    logger.info("\n输出文件:")
    logger.info(f"  {config.CLEANED_DOCUMENTS}")
    logger.info(f"  {config.TOKENIZED_DOCUMENTS}")
    logger.info(f"  {config.DOCUMENT_STATISTICS}")
    logger.info(f"  {config.NGRAM_STATISTICS}")
    logger.info(f"  {config.KEYWORD_CANDIDATE_POOL}")
    logger.info(f"  {config.LOG_FILE}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
