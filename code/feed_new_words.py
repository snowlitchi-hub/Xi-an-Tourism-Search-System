# -*- coding: utf-8 -*-
"""
新词回灌脚本 - 西安市旅游检索系统

功能：
1. 从 new_words.json 筛选高质量候选新词
2. 合并到领域核心词典，生成 v2 版本
3. 使用扩展词典重新运行 Viterbi 分词
4. 输出 v2 分词结果和单字率对比报告

筛选标准：
- PMI >= 30（强内部凝固度）或
- min(左熵, 右熵) >= 1.5（边界自由度高）
- 附加：跳过非词首字符开头的片段
"""

import json
import logging
import os
import sys
import math
from typing import List, Set, Dict, Tuple

from tqdm import tqdm

# 确保 code 目录在 Python 路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from tokenizer import XiAnTokenizer
from viterbi import ViterbiTokenizer
from language_model import NGramLanguageModel

# ==================== 配置 ====================

NEW_WORDS_FILE = os.path.join(config.OUTPUT_DIR, "new_words.json")
ORIGINAL_DICT = config.DOMAIN_WORDS_FILE
V2_DICT = os.path.join(config.DATA_DIR, "西安特有词汇词表_v2.txt")
V2_VITERBI_RESULT = os.path.join(config.OUTPUT_DIR, "viterbi_result_v2.json")
V2_REPORT = os.path.join(config.OUTPUT_DIR, "v2_feed_report.json")
V2_LOG_FILE = os.path.join(config.LOG_DIR, "feed_new_words.log")

# PMI 和熵阈值
PMI_THRESHOLD = 30.0
ENTROPY_THRESHOLD = 1.5  # "中" 等水平的熵

# 非词首字符 — 这些字符不太可能作为词的开头
# (字符在词中间或末尾出现，如后缀、助词、方位词等)
NON_INITIAL_CHARS = set(
    "的着了过在把被从对到比跟向将让给为"
    "与同和及或并而但且乃其"
    "个只条位种类样些点处"
    "于以以之内外上下左右前后"
    "场座幢间门户窗口"
    "陵院宫馆园区楼巷街路号"
)

# 明确排除的非旅游通用词或UI相关词
EXCLUDED_WORDS = {
    "微信公众号", "佳答案谢了", "点绿色采纳", "欢迎点一个",
    "欢迎点一", "帮到您请点", "帮到你请点", "希望帮到",
    "基本陈列", "法定节假日", "采纳请问", "采纳",
    "绿色采纳", "基本陈", "您的歌演出",
}


def setup_logging():
    """配置日志。"""
    os.makedirs(config.LOG_DIR, exist_ok=True)
    logger = logging.getLogger("feed_new_words")
    logger.setLevel(logging.INFO)

    # 避免重复添加 handler
    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        fh = logging.FileHandler(V2_LOG_FILE, mode='w', encoding='utf-8')
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def load_original_dict(filepath: str) -> Set[str]:
    """加载原始领域词典。

    Args:
        filepath: 词典文件路径

    Returns:
        原始词集合
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"词典文件不存在: {filepath}")

    words = set()
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if word:
                words.add(word)
    return words


def load_new_words(filepath: str) -> List[Dict]:
    """加载新词发现结果。

    Args:
        filepath: new_words.json 路径

    Returns:
        新词列表
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"新词文件不存在: {filepath}")

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("new_words.json 格式错误，应为数组")

    return data


def is_valid_word_start(word: str) -> bool:
    """检查词是否以合理的词首字符开头。

    Args:
        word: 候选词

    Returns:
        是否以合理的词首字符开头
    """
    if not word:
        return False
    first_char = word[0]
    # 跳过非词首字符开头
    if first_char in NON_INITIAL_CHARS:
        # 但允许2字词如果也出现在词典中（如"温泉"）
        return False
    return True


def filter_new_words(
    new_words: List[Dict],
    existing_dict: Set[str],
) -> List[str]:
    """筛选高质量新词。

    条件：
    1. PMI >= PMI_THRESHOLD 或 min(左熵, 右熵) >= ENTROPY_THRESHOLD
    2. 以合理词首字符开头
    3. 不在排除列表中
    4. 不重复已有词

    Args:
        new_words: 候选新词列表
        existing_dict: 已有词典

    Returns:
        筛选后的新词列表
    """
    filtered = []
    rejected_reasons = {"low_quality": 0, "bad_start": 0, "excluded": 0, "dup": 0}

    for item in new_words:
        word = item.get("word", "").strip()
        if not word:
            continue

        pmi = item.get("pmi", 0)
        left_ent = item.get("left_entropy", 0)
        right_ent = item.get("right_entropy", 0)
        min_ent = min(left_ent, right_ent)

        # 条件1：PMI 或 熵
        if pmi < PMI_THRESHOLD and min_ent < ENTROPY_THRESHOLD:
            rejected_reasons["low_quality"] += 1
            continue

        # 条件2：词首字符
        if not is_valid_word_start(word):
            rejected_reasons["bad_start"] += 1
            continue

        # 条件3：排除列表
        if word in EXCLUDED_WORDS:
            rejected_reasons["excluded"] += 1
            continue

        # 条件4：不重复
        if word in existing_dict:
            rejected_reasons["dup"] += 1
            continue

        filtered.append(word)

    return filtered, rejected_reasons


def write_v2_dict(original_words: Set[str], new_words: List[str], filepath: str):
    """写入 v2 版本词典。

    Args:
        original_words: 原始词集合
        new_words: 新增词列表
        filepath: 输出路径
    """
    all_words = sorted(original_words | set(new_words))
    with open(filepath, 'w', encoding='utf-8') as f:
        for word in all_words:
            f.write(word + '\n')
    return all_words


def compute_single_char_ratio(tokens: List[str]) -> float:
    """计算单字率。

    Args:
        tokens: 分词结果

    Returns:
        单字词占比
    """
    if not tokens:
        return 0.0
    single = sum(1 for w in tokens if len(w) == 1 and '\u4e00' <= w <= '\u9fff')
    return single / len(tokens)


def analyze_viterbi_result(filepath: str, sample_size: int = 500) -> Dict:
    """分析 Viterbi 分词结果的单字率和词数。

    Args:
        filepath: 分词结果文件路径
        sample_size: 抽样分析文档数

    Returns:
        统计信息
    """
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 抽样
    import random
    random.seed(42)
    sampled = random.sample(data, min(sample_size, len(data)))

    total_words = 0
    total_single = 0
    for doc in sampled:
        tokens = doc.get("tokens", [])
        total_words += len(tokens)
        total_single += sum(1 for w in tokens if len(w) == 1 and '\u4e00' <= w <= '\u9fff')

    return {
        "sampled_docs": len(sampled),
        "total_tokens": total_words,
        "single_char_tokens": total_single,
        "single_char_ratio": round(total_single / total_words, 6) if total_words else 0,
    }


def main():
    """主函数：新词回灌 + 重新分词。"""
    logger = setup_logging()
    logger.info("=" * 60)
    logger.info("新词回灌脚本启动")
    logger.info("=" * 60)

    # ==================== 第一步：加载数据 ====================
    logger.info("-" * 40)
    logger.info("第一步：加载原始词典和新词")
    logger.info("-" * 40)

    original_words = load_original_dict(ORIGINAL_DICT)
    logger.info(f"原始词典大小: {len(original_words)}")

    new_words_raw = load_new_words(NEW_WORDS_FILE)
    logger.info(f"候选新词总数: {len(new_words_raw)}")

    # ==================== 第二步：筛选新词 ====================
    logger.info("-" * 40)
    logger.info("第二步：筛选高质量新词")
    logger.info("-" * 40)
    logger.info(f"筛选条件: PMI>={PMI_THRESHOLD} OR min_熵>={ENTROPY_THRESHOLD}")

    new_words, rejected = filter_new_words(new_words_raw, original_words)
    logger.info(f"  - 低质量(PMI/熵不达标): {rejected['low_quality']}")
    logger.info(f"  - 非词首开头: {rejected['bad_start']}")
    logger.info(f"  - 排除列表: {rejected['excluded']}")
    logger.info(f"  - 重复已有词: {rejected['dup']}")
    logger.info(f"  - 最终新增: {len(new_words)} 个")

    if not new_words:
        logger.warning("没有新词需要添加！")
        return

    # 打印新增词
    logger.info("新增词列表:")
    for w in new_words:
        logger.info(f"  + {w}")

    # ==================== 第三步：生成 v2 词典 ====================
    logger.info("-" * 40)
    logger.info("第三步：生成新词典")
    logger.info("-" * 40)

    all_words = write_v2_dict(original_words, new_words, V2_DICT)
    logger.info(f"新词典已保存至: {V2_DICT}")
    logger.info(f"新词典大小: {len(all_words)} (原{len(original_words)} + 新{len(new_words)})")

    # ==================== 第四步：加载停用词 ====================
    logger.info("-" * 40)
    logger.info("第四步：加载停用词表")
    logger.info("-" * 40)

    if not os.path.exists(config.STOPWORDS_FILE):
        raise FileNotFoundError(f"停用词表不存在: {config.STOPWORDS_FILE}")

    stopwords = set()
    with open(config.STOPWORDS_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            word = line.strip()
            if word:
                stopwords.add(word)
    logger.info(f"停用词: {len(stopwords)} 个")

    # ==================== 第五步：构建分词词典 ====================
    logger.info("-" * 40)
    logger.info("第五步：构建分词词典")
    logger.info("-" * 40)

    # 从 tokenized_documents.json 提取高频词
    if os.path.exists(config.TOKENIZED_DOCUMENTS):
        with open(config.TOKENIZED_DOCUMENTS, 'r', encoding='utf-8') as f:
            tok_data = json.load(f)
        word_freq = {}
        for doc in tqdm(tok_data, desc="统计词频"):
            for token in doc.get('tokens', []):
                token = token.strip()
                if token:
                    word_freq[token] = word_freq.get(token, 0) + 1

        seg_dict = set(all_words)
        for word, freq in word_freq.items():
            if freq >= config.MIN_WORD_FREQ_FOR_DICT:
                seg_dict.add(word)
        logger.info(f"分词词典: 基础{len(all_words)} + 高频词{len(seg_dict)-len(all_words)} = 共{len(seg_dict)}")
    else:
        seg_dict = set(all_words)
        logger.warning("tokenized_documents.json 不存在，仅使用词典")

    # ==================== 第六步：重建语言模型 ====================
    logger.info("-" * 40)
    logger.info("第六步：重建语言模型")
    logger.info("-" * 40)

    if os.path.exists(config.TOKENIZED_DOCUMENTS):
        lm = NGramLanguageModel()
        lm.build_from_tokenized_documents(config.TOKENIZED_DOCUMENTS)
        logger.info(f"语言模型: 词表={lm.vocab_size}, 总词数={lm.total_words}")
    else:
        logger.warning("语言模型未加载，Viterbi 将降级为仅词典匹配")
        lm = None

    # ==================== 第七步：重新 Viterbi 分词 ====================
    logger.info("-" * 40)
    logger.info("第七步：使用新词典重跑 Viterbi 分词")
    logger.info("-" * 40)

    with open(config.CLEANED_DOCUMENTS, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    logger.info(f"待分词文档: {len(documents)} 篇")

    viterbi_tokenizer = ViterbiTokenizer(seg_dict, lm) if lm else ViterbiTokenizer(seg_dict, None)

    results = []
    for doc in tqdm(documents, desc="Viterbi分词v2"):
        doc_id = doc.get('doc_id', 0)
        content = doc.get('content', '')
        if not content:
            results.append({"doc_id": doc_id, "tokens": []})
            continue
        try:
            tokens = viterbi_tokenizer.tokenize(content)
            results.append({"doc_id": doc_id, "tokens": tokens})
        except Exception as e:
            logger.warning(f"文档 {doc_id} 分词出错: {e}")
            results.append({"doc_id": doc_id, "tokens": []})

    with open(V2_VITERBI_RESULT, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info(f"Viterbi v2 结果已保存至: {V2_VITERBI_RESULT}")

    # ==================== 第八步：统计对比 ====================
    logger.info("-" * 40)
    logger.info("第八步：单字率对比分析")
    logger.info("-" * 40)

    # v1 结果
    v1_stats = {"single_char_ratio": "N/A", "source": "原版 viterbi_result.json"}
    if os.path.exists(config.VITERBI_RESULT):
        v1_stats = analyze_viterbi_result(config.VITERBI_RESULT)

    # v2 结果
    v2_stats = analyze_viterbi_result(V2_VITERBI_RESULT)

    logger.info(f"原版 Viterbi (v1):")
    logger.info(f"  抽样文档: {v1_stats['sampled_docs']}")
    logger.info(f"  总词数: {v1_stats['total_tokens']}")
    logger.info(f"  单字词数: {v1_stats['single_char_tokens']}")
    logger.info(f"  单字率: {v1_stats['single_char_ratio']*100:.2f}%")

    logger.info(f"新版 Viterbi (v2):")
    logger.info(f"  抽样文档: {v2_stats['sampled_docs']}")
    logger.info(f"  总词数: {v2_stats['total_tokens']}")
    logger.info(f"  单字词数: {v2_stats['single_char_tokens']}")
    logger.info(f"  单字率: {v2_stats['single_char_ratio']*100:.2f}%")

    if isinstance(v1_stats['single_char_ratio'], float):
        improvement = (v1_stats['single_char_ratio'] - v2_stats['single_char_ratio']) * 100
        logger.info(f"  单字率变化: {improvement:+.2f} 个百分点")

    # ==================== 保存报告 ====================
    report = {
        "original_dict_size": len(original_words),
        "new_words_candidates": len(new_words_raw),
        "new_words_added": len(new_words),
        "new_words_list": new_words,
        "v2_dict_size": len(all_words),
        "viterbi_v1": {
            "single_char_ratio": v1_stats.get('single_char_ratio', 'N/A'),
            "total_tokens": v1_stats.get('total_tokens', 'N/A'),
        },
        "viterbi_v2": {
            "single_char_ratio": v2_stats['single_char_ratio'],
            "total_tokens": v2_stats['total_tokens'],
        },
        "outputs": {
            "v2_dict": V2_DICT,
            "v2_viterbi": V2_VITERBI_RESULT,
        },
        "filter_rejected": rejected,
    }

    with open(V2_REPORT, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"回灌报告已保存至: {V2_REPORT}")

    logger.info("=" * 60)
    logger.info("新词回灌完成!")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
