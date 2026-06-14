# -*- coding: utf-8 -*-
"""
工具函数模块 - 西安市旅游智能检索系统
提供文本清洗、分词、统计等通用功能
"""

import re
import json
import logging
from typing import List, Dict, Set, Tuple, Optional, Any
from collections import Counter, defaultdict

import jieba

logger = logging.getLogger(__name__)


def detect_encoding(file_path: str, encodings: List[str]) -> str:
    """
    自动检测文件编码。

    Args:
        file_path: 文件路径
        encodings: 待尝试的编码列表

    Returns:
        检测到的编码名称

    Raises:
        UnicodeDecodeError: 如果所有编码都无法解码
    """
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                f.read(1024)  # 读取前1KB测试
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise UnicodeDecodeError(f"无法解码文件: {file_path}")


def read_text_file(file_path: str, encodings: List[str]) -> List[str]:
    """
    读取文本文件，自动检测编码，返回非空行列表。

    Args:
        file_path: 文件路径
        encodings: 待尝试的编码列表

    Returns:
        非空行列表
    """
    encoding = detect_encoding(file_path, encodings)
    logger.info(f"文件 {file_path} 使用编码: {encoding}")
    with open(file_path, "r", encoding=encoding) as f:
        lines = [line.strip() for line in f if line.strip()]
    logger.info(f"读取 {len(lines)} 行")
    return lines


def clean_html_tags(text: str) -> str:
    """
    去除HTML标签。

    Args:
        text: 原始文本

    Returns:
        去除HTML标签后的文本
    """
    return re.sub(r"<[^>]+>", "", text)


def clean_urls(text: str) -> str:
    """
    去除URL链接。

    Args:
        text: 原始文本

    Returns:
        去除URL后的文本
    """
    text = re.sub(r"https?://[^\s]+", "", text)
    text = re.sub(r"www\.[^\s]+", "", text)
    return text


def clean_special_chars(text: str) -> str:
    """
    去除特殊字符，只保留中文、英文、数字和常用标点。

    Args:
        text: 原始文本

    Returns:
        清洗后的文本
    """
    # 保留：中文、英文字母、数字、中文标点、英文标点
    text = re.sub(
        r"[^a-zA-Z0-9\u4e00-\u9fff\uff00-\uffef\u3000-\u303f.,!?;:()（）！？。，；：\"\"''【】《》+\-]",
        " ", text
    )
    return text


def normalize_whitespace(text: str) -> str:
    """
    规范化空白字符：将连续空白替换为单个空格，去除首尾空白。

    Args:
        text: 原始文本

    Returns:
        规范化后的文本
    """
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_text(text: str) -> str:
    """
    综合文本清洗函数：去除HTML标签、URL、特殊字符、规范化空白。

    Args:
        text: 待清洗的文本

    Returns:
        清洗后的文本
    """
    if not text or not isinstance(text, str):
        return ""
    text = clean_html_tags(text)
    text = clean_urls(text)
    text = clean_special_chars(text)
    text = normalize_whitespace(text)
    return text


def load_stopwords(file_path: str, encodings: List[str]) -> Set[str]:
    """
    加载停用词表。

    Args:
        file_path: 停用词文件路径
        encodings: 编码列表

    Returns:
        停用词集合
    """
    words = read_text_file(file_path, encodings)
    stopwords = set()
    for w in words:
        w = w.strip()
        if w:
            stopwords.add(w)
    logger.info(f"加载停用词 {len(stopwords)} 个")
    return stopwords


def load_domain_words(file_path: str, encodings: List[str]) -> List[str]:
    """
    加载西安旅游领域核心词表。

    Args:
        file_path: 词表文件路径
        encodings: 编码列表

    Returns:
        领域词列表
    """
    words = read_text_file(file_path, encodings)
    logger.info(f"加载西安领域词 {len(words)} 个")
    return words


def init_jieba(domain_words_file: str, encodings: List[str]) -> None:
    """
    初始化jieba分词器，加载领域词典。

    Args:
        domain_words_file: 领域词表文件路径
        encodings: 编码列表
    """
    encoding = detect_encoding(domain_words_file, encodings)
    jieba.load_userdict(domain_words_file)
    logger.info(f"jieba用户词典加载完成: {domain_words_file} (编码: {encoding})")


def tokenize(text: str, stopwords: Set[str]) -> List[str]:
    """
    对文本进行分词并过滤停用词。

    Args:
        text: 待分词文本
        stopwords: 停用词集合

    Returns:
        分词后的词列表
    """
    if not text:
        return []
    words = jieba.lcut(text)
    # 过滤空串、单字符（非中文字符且不是数字）和停用词
    filtered = []
    for w in words:
        w = w.strip()
        if not w:
            continue
        if w in stopwords:
            continue
        # 过滤单字符停用词（单个非中文字符或常见的单字虚词）
        if len(w) == 1:
            # 如果是单个中文字且有实际意义则保留（如"秦"、"唐"）
            if not ('\u4e00' <= w <= '\u9fff'):
                continue
        filtered.append(w)
    return filtered


def compute_text_statistics(texts: List[str]) -> Dict[str, float]:
    """
    计算文本长度统计信息。

    Args:
        texts: 文本列表

    Returns:
        包含平均长度、最大长度、最小长度、中位数的字典
    """
    lengths = [len(t) for t in texts if t]
    if not lengths:
        return {"avg": 0.0, "max": 0, "min": 0, "median": 0}

    sorted_lengths = sorted(lengths)
    n = len(sorted_lengths)

    return {
        "avg": round(sum(lengths) / n, 2),
        "max": max(lengths),
        "min": min(lengths),
        "median": sorted_lengths[n // 2] if n % 2 == 1
        else (sorted_lengths[n // 2 - 1] + sorted_lengths[n // 2]) / 2
    }


def compute_word_frequency(
    tokenized_docs: List[List[str]]
) -> Counter:
    """
    统计词频（全局词频）。

    Args:
        tokenized_docs: 分词后的文档列表

    Returns:
        词频Counter对象
    """
    counter = Counter()
    for tokens in tokenized_docs:
        counter.update(tokens)
    return counter


def compute_document_frequency(
    tokenized_docs: List[List[str]]
) -> Counter:
    """
    统计文档频率DF（包含某个词的文档数）。

    Args:
        tokenized_docs: 分词后的文档列表

    Returns:
        文档频率Counter对象
    """
    df_counter = Counter()
    for tokens in tokenized_docs:
        unique_tokens = set(tokens)
        df_counter.update(unique_tokens)
    return df_counter


def compute_ngram_frequency(
    tokenized_docs: List[List[str]],
    n: int
) -> Tuple[Counter, Counter]:
    """
    统计N-Gram的全局词频和文档频率。

    Args:
        tokenized_docs: 分词后的文档列表
        n: n-gram的n值（1=unigram, 2=bigram, 3=trigram）

    Returns:
        (freq_counter, df_counter) 词频计数器和文档频率计数器
    """
    freq_counter = Counter()
    df_counter = Counter()

    for tokens in tokenized_docs:
        if len(tokens) < n:
            continue
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = " ".join(tokens[i:i + n])
            ngrams.append(ngram)
        freq_counter.update(ngrams)
        df_counter.update(set(ngrams))

    return freq_counter, df_counter


def compute_domain_word_coverage(
    tokenized_docs: List[List[str]],
    domain_words: List[str]
) -> Dict[str, Any]:
    """
    计算领域词在文档中的覆盖率。

    Args:
        tokenized_docs: 分词后的文档列表
        domain_words: 领域词列表

    Returns:
        {
            "total": 领域词总数,
            "appeared": 出现过的领域词数,
            "ratio": 覆盖率,
            "appeared_words": 出现过的领域词列表,
            "word_frequencies": {词: 频次}
        }
    """
    domain_set = set(domain_words)
    word_freq = Counter()
    for tokens in tokenized_docs:
        for w in tokens:
            if w in domain_set:
                word_freq[w] += 1

    appeared = list(word_freq.keys())
    total = len(domain_words)
    appeared_count = len(appeared)
    ratio = round(appeared_count / total, 4) if total > 0 else 0.0

    return {
        "total": total,
        "appeared": appeared_count,
        "ratio": ratio,
        "appeared_words": appeared,
        "word_frequencies": dict(word_freq.most_common())
    }


def build_candidate_keywords(
    unigram_freq: Counter,
    unigram_df: Counter,
    bigram_freq: Counter,
    bigram_df: Counter,
    trigram_freq: Counter,
    trigram_df: Counter,
    domain_words: List[str],
    top_unigram: int = 500,
    top_bigram: int = 300,
    top_trigram: int = 200
) -> List[str]:
    """
    构建候选关键词池。

    来源：
    - 高频词 Top500
    - 西安领域词（全部保留）
    - 高频Bigram Top300
    - 高频Trigram Top200

    Args:
        unigram_freq: Unigram词频
        unigram_df: Unigram文档频率
        bigram_freq: Bigram词频
        bigram_df: Bigram文档频率
        trigram_freq: Trigram词频
        trigram_df: Trigram文档频率
        domain_words: 领域词列表
        top_unigram: 保留的高频词数
        top_bigram: 保留的高频Bigram数
        top_trigram: 保留的高频Trigram数
        domain_words: 领域词列表

    Returns:
        候选关键词列表（去重）
    """
    candidates = set()

    # 1. 高频词
    for word, _ in unigram_freq.most_common(top_unigram):
        candidates.add(word)

    # 2. 西安领域词（全部保留）
    for word in domain_words:
        candidates.add(word)

    # 3. 高频Bigram
    for ngram, _ in bigram_freq.most_common(top_bigram):
        candidates.add(ngram)

    # 4. 高频Trigram
    for ngram, _ in trigram_freq.most_common(top_trigram):
        candidates.add(ngram)

    # 过滤：去除空串和空白字符
    result = sorted([c for c in candidates if c and c.strip()])
    return result


def save_json(data: Any, file_path: str) -> None:
    """
    将数据保存为JSON文件，确保目录存在。

    Args:
        data: 要保存的数据
        file_path: 保存路径
    """
    import os
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info(f"已保存: {file_path} ({os.path.getsize(file_path)} bytes)")


def load_json(file_path: str) -> Any:
    """
    加载JSON文件。

    Args:
        file_path: 文件路径

    Returns:
        解析后的数据
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)
