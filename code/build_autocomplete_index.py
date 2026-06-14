# -*- coding: utf-8 -*-
"""
西安旅游 · 搜索下拉提示候选词索引构建脚本
=============================================
数据来源：
  - tupu_data8.csv（景区官方名称）
  - cleaned_documents.json（景区标题 + 问答问题）
  - 西安特有词汇词表_v2.txt（领域词）

输出 autocomplete_index.json（前缀→候选列表）

关键设计：
  - 每个候选词生成 ALL 前缀（1~N字符），支持单字输入
  - 每条候选带 score，排序按 score 降序
  - 著名景区名称添加 boost 保证排前
  - max_results=10，每个前缀最多 10 条候选
"""

import json
import os
import re
import sys
import io
from collections import defaultdict

# 修复控制台编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ============================================================
# 1. 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')
STATIC_DATA_DIR = os.path.join(BASE_DIR, 'web_app', 'static', 'data')

CLEANED_DOCS_PATH = os.path.join(OUTPUT_DIR, 'cleaned_documents.json')
WORDLIST_PATH = os.path.join(DATA_DIR, '西安特有词汇词表_v2.txt')
STOPWORDS_PATH = os.path.join(DATA_DIR, 'hit_stopwords.txt')
OUTPUT_PATH = os.path.join(STATIC_DATA_DIR, 'autocomplete_index.json')

os.makedirs(STATIC_DATA_DIR, exist_ok=True)

# ============================================================
# 热门景区名单（用于 boost，保证排前）
# ============================================================
HOT_ATTRACTIONS = {
    '兵马俑', '秦始皇兵马俑', '秦兵马俑', '秦陵兵马俑',
    '大雁塔', '小雁塔', '钟楼', '鼓楼', '西安钟楼', '西安鼓楼',
    '回民街', '华清宫', '华清池', '骊山',
    '陕西历史博物馆', '西安博物院', '西安碑林博物馆',
    '大唐不夜城', '大唐芙蓉园', '大明宫', '大明宫国家遗址公园',
    '西安城墙', '明城墙', '永兴坊',
    '秦始皇陵', '秦始皇帝陵', '秦始皇帝陵博物院',
    '华山', '法门寺', '乾陵', '茂陵', '黄帝陵', '壶口瀑布',
    '秦岭', '西安钟楼', '半坡博物馆', '曲江池',
}

# ============================================================
# 2. 加载数据
# ============================================================

def load_stopwords(path):
    """加载停用词"""
    stopwords = set()
    if not os.path.exists(path):
        return stopwords
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            w = line.strip()
            if w:
                stopwords.add(w)
    return stopwords


def load_domain_words(path):
    """加载领域词表"""
    words = set()
    if not os.path.exists(path):
        return words
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            w = line.strip()
            if w and len(w) >= 2:
                words.add(w)
    print(f"  [领域词表] {len(words)} 个词")
    return words


def load_cleaned_documents(path):
    """加载清洗后的文档"""
    with open(path, 'r', encoding='utf-8') as f:
        docs = json.load(f)

    attractions = []
    qas = []
    for d in docs:
        source = d.get('source', '')
        if source == 'attraction':
            attractions.append(d)
        elif source == 'qa':
            qas.append(d)

    print(f"  [景区文档] {len(attractions)} 篇")
    print(f"  [问答文档] {len(qas)} 篇")
    return attractions, qas


# ============================================================
# 3. 提取候选词
# ============================================================

def extract_entity_candidates(attractions, domain_words):
    """从景区文档中提取实体候选词"""
    candidates = set()

    for doc in attractions:
        title = doc.get('title', '').strip()
        if not title:
            continue

        # 添加完整标题
        clean_title_full = re.sub(r'\s*[（(]\s*', '(', title)
        clean_title_full = re.sub(r'\s*[）)]\s*', ')', clean_title_full)
        candidates.add(clean_title_full)

        # 从标题中提取领域词匹配（全部匹配）
        for dw in sorted(domain_words, key=len, reverse=True):
            if dw in title:
                candidates.add(dw)

        # 对标题做简单切分
        clean_title = re.sub(r'[（(][^)）]*[)）]', '', title)
        parts = re.split(r'[，,、\s]+', clean_title)
        for p in parts:
            p = p.strip()
            if len(p) >= 2:
                candidates.add(p)

        # 括号内的别名
        aliases = re.findall(r'[（(]([^)）]+)[)）]', title)
        for a in aliases:
            a = a.strip()
            if len(a) >= 2:
                candidates.add(a)
                # 别名中的逗号分隔（如 "秦陵,兵马俑"）
                for sub in re.split(r'[,，、\s]+', a):
                    sub = sub.strip()
                    if len(sub) >= 2:
                        candidates.add(sub)

    return candidates


def extract_qa_candidates(qa_docs, domain_words, stopwords, max_docs=5000):
    """
    从问答数据中提取高频短语和长尾词候选。
    只提取干净、简短、有意义的短句（4~12字）。
    """
    import jieba

    # 加载领域词到 jieba
    for w in domain_words:
        jieba.add_word(w, freq=50, tag='n')
    extra_entities = [
        '兵马俑', '华清宫', '华清池', '大雁塔', '小雁塔', '钟楼', '鼓楼',
        '西安城墙', '明城墙', '大唐不夜城', '大唐芙蓉园', '大明宫',
        '陕西历史博物馆', '西安碑林博物馆', '回民街', '永兴坊',
        '秦始皇陵', '秦始皇帝陵', '骊山', '秦岭', '西安钟楼',
        '半坡博物馆', '法门寺', '乾陵', '茂陵', '华山', '黄帝陵',
        '壶口瀑布', '延安', '西安博物院', '曲江池', '寒窑'
    ]
    for w in extra_entities:
        jieba.add_word(w, freq=200, tag='n')

    qa_suffixes = sorted([
        '开放时间', '值得去吗', '好玩吗', '一日游', '两日游', '三日游',
        '在哪里', '在哪儿', '怎么去', '怎么走', '怎么坐车', '怎么回',
        '多少钱', '门票价格', '门票', '价格', '路线', '攻略',
        '地址', '电话', '交通', '住宿', '美食', '推荐',
        '参观', '游览', '预约', '是否需要', '注意事项'
    ], key=len, reverse=True)

    noise_patterns = [
        '西安咸阳国际机场', '咸阳国际机场', '机场大巴', '火车站',
        '北大街', '南大街', '解放路', '陇海', '纺织城',
        '秦始皇兵马俑博物馆三个铜车马', '兵马俑博物馆建议参观',
        '秦始皇兵马俑博物馆参观', '从华山北峰上', '从华山西峰上'
    ]

    qa_phrases = set()
    count = 0

    for doc in qa_docs:
        content = doc.get('content', '')
        if not content:
            continue

        count += 1
        if count > max_docs:
            break

        # 提取问题部分（第一个问号/句号之前的内容）
        first_sentence = ''
        for sep in ['？', '?', '。', '！', '!']:
            idx = content.find(sep)
            if idx > 0:
                first_sentence = content[:idx]
                break

        if not first_sentence or len(first_sentence) < 4:
            first_sentence = content[:60]

        # 清洗
        clean_text = re.sub(r'[^\u4e00-\u9fff\w]', ' ', first_sentence)
        clean_text = re.sub(r'\s+', ' ', clean_text).strip()
        if len(clean_text) < 4:
            continue

        # 分词
        words = jieba.lcut(clean_text)
        words = [w.strip() for w in words
                 if len(w.strip()) >= 2
                 and w.strip() not in stopwords
                 and not re.match(r'^\d+$', w)]

        if len(words) < 2:
            continue

        # 方法1：含领域词/景区名的短短语
        for i in range(len(words)):
            dw = words[i]
            if dw in domain_words or dw in extra_entities:
                if 4 <= len(dw) <= 10:
                    qa_phrases.add(dw)
            if i < len(words) - 1:
                bigram = words[i] + words[i + 1]
                dw_in = any(w in domain_words or w in extra_entities for w in (words[i], words[i + 1]))
                if dw_in and 4 <= len(bigram) <= 12:
                    qa_phrases.add(bigram)

        # 方法2："景区名+后缀"模式
        for i, w in enumerate(words):
            if w in domain_words or w in extra_entities:
                for j in range(i + 1, min(i + 4, len(words))):
                    suffix_seq = ''.join(words[i + 1:j + 1])
                    for suffix in qa_suffixes:
                        if suffix.startswith(suffix_seq) or suffix_seq.startswith(suffix):
                            combined = w + suffix_seq
                            if 4 <= len(combined) <= 12:
                                qa_phrases.add(combined)

        # 方法3：问题词引导的短查询
        q_words = {'怎么', '如何', '哪里', '什么', '哪些', '几', '哪'}
        for i in range(len(words) - 1):
            if words[i] in q_words:
                phrase = ''.join(words[i:i + 2])
                if 4 <= len(phrase) <= 10:
                    qa_phrases.add(phrase)
            if i < len(words) - 2:
                if words[i] in q_words:
                    phrase = ''.join(words[i:i + 3])
                    if 4 <= len(phrase) <= 11:
                        qa_phrases.add(phrase)

    # 最终过滤
    filtered = set()
    for phrase in qa_phrases:
        phrase = phrase.strip()
        if len(phrase) < 4 or len(phrase) > 12:
            continue
        if any(phrase.startswith(s) or phrase.endswith(s) for s in stopwords if len(s) >= 2):
            continue
        if re.search(r'\d{3,}', phrase):
            continue
        if any(np in phrase for np in noise_patterns):
            continue
        route_indicators = ['怎么西安', '怎么北', '怎么从', '怎么去西安', '怎么去从', '怎么咸阳']
        if any(ri in phrase for ri in route_indicators):
            continue
        if '西安' in phrase and len(phrase) >= 10:
            entity_count = sum(1 for e in extra_entities if e in phrase)
            if entity_count >= 2:
                continue
        filtered.add(phrase)

    print(f"  [问答短语] 原始 {len(qa_phrases)} 个, 过滤后 {len(filtered)} 个")
    return filtered


def extract_attraction_titles_from_csv():
    """直接从CSV提取景区名称作为补充"""
    import pandas as pd
    csv_path = os.path.join(DATA_DIR, 'tupu_data8.csv')
    names = set()
    try:
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        name_col = None
        for col in df.columns:
            col_clean = col.strip().replace('\ufeff', '')
            if col_clean in ('景点', '景区', '名称', 'name'):
                name_col = col
                break
        if name_col:
            for name in df[name_col].dropna():
                name = str(name).strip()
                if name and len(name) >= 2:
                    names.add(name)
        for col in df.columns:
            col_clean = col.strip().replace('\ufeff', '')
            if '标题' in col_clean or 'title' in col_clean.lower():
                for title in df[col].dropna():
                    title = str(title).strip()
                    if title and len(title) >= 2:
                        names.add(title)
    except Exception as e:
        print(f"  [警告] 读取CSV景区名失败: {e}")
    return names


# ============================================================
# 4. 评分 + 全前缀索引构建
# ============================================================

def compute_score(text, entry_type):
    """
    计算候选词的评分（越大越靠前）。

    评分公式：
      base = 类型基础分 (attraction=10000, domain=5000, qa=1000)
      + hot_boost (热门景区 +50000)
      + length_bonus (短词加分，鼓励精确匹配)
      - penalty (噪声惩罚)
    """
    # 类型基础分
    base = {'attraction': 10000, 'domain': 5000, 'qa': 1000}.get(entry_type, 0)

    # 热门景区 boost
    hot_boost = 50000 if text in HOT_ATTRACTIONS else 0

    # 短词加分：2字词+1000, 3字词+500, 4字词+200
    length_bonus = 0
    if len(text) == 2:
        length_bonus = 1000
    elif len(text) == 3:
        length_bonus = 500
    elif len(text) == 4:
        length_bonus = 200

    return base + hot_boost + length_bonus


def build_full_prefix_index(word_entries, max_per_prefix=10):
    """
    构建全前缀+单字索引。
    对每个候选词生成：
      - 所有长度（1~N）的前缀
      - 所有单字符后缀（位置2+），支持"俑"匹配"兵马俑"、"塔"匹配"大雁塔"
    
    输入: word_entries = [ {text, type, score}, ... ]
    输出: { "兵": [{text, type, score}, ...], "马": [...], "俑": [...], ... }
    """
    prefix_map = defaultdict(list)
    seen_pair = set()  # (prefix, word) 去重

    for entry in word_entries:
        word = entry['text']
        # 生成长度 1 到 len(word) 的所有前缀
        for length in range(1, len(word) + 1):
            prefix = word[:length]
            pair = (prefix, word)
            if pair not in seen_pair:
                seen_pair.add(pair)
                prefix_map[prefix].append(entry)
        
        # 生成位置 2+ 的单字符后缀（"兵马俑" → "马", "俑"）
        # 用于支持"俑"匹配"兵马俑"、"塔"匹配"大雁塔"等场景
        if len(word) >= 3:
            for pos in range(1, len(word)):
                infix = word[pos]
                pair = (infix, word)
                if pair not in seen_pair:
                    seen_pair.add(pair)
                    prefix_map[infix].append(entry)

    # 对每个前缀按 score 降序排列，取 top N
    for prefix in prefix_map:
        prefix_map[prefix].sort(key=lambda x: -x['score'])
        prefix_map[prefix] = prefix_map[prefix][:max_per_prefix]

    return dict(prefix_map)


# ============================================================
# 5. 主流程
# ============================================================

def main():
    print("=" * 60)
    print("西安旅游 · 搜索下拉提示索引构建 v3（全前缀+评分排序）")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    attractions, qas = load_cleaned_documents(CLEANED_DOCS_PATH)
    stopwords = load_stopwords(STOPWORDS_PATH)
    domain_words = load_domain_words(WORDLIST_PATH)

    # 2. 提取景区实体候选
    print("\n[2/5] 提取景区实体候选词...")
    entity_candidates = extract_entity_candidates(attractions, domain_words)
    csv_names = extract_attraction_titles_from_csv()
    entity_names = entity_candidates | csv_names
    print(f"  景区实体候选: {len(entity_names)} 个")
    if '兵马俑' in entity_names:
        print(f"  [OK] 兵马俑 在实体候选词中")
    else:
        print(f"  [MISS] 兵马俑 不在实体候选词中!")

    # 3. 提取问答长尾候选
    print("\n[3/5] 提取问答长尾候选词...")
    qa_phrases = extract_qa_candidates(qas, domain_words, stopwords, max_docs=8000)

    # 4. 合并候选词 + 计算评分
    print("\n[4/5] 合并候选词并计算评分...")
    word_entries = {}  # text -> {text, type, score}

    # 4a. 景区名 → attraction 类型
    for name in entity_names:
        clean = re.sub(r'[（(][^)）]*[)）]', '', name).strip()
        if len(clean) >= 2:
            score = compute_score(clean, 'attraction')
            word_entries[clean] = {'text': clean, 'type': 'attraction', 'score': score}
        if clean != name and len(name) >= 2:
            score = compute_score(name, 'attraction')
            word_entries[name] = {'text': name, 'type': 'attraction', 'score': score}

    # 4b. 领域词 → domain 类型
    for dw in domain_words:
        if dw not in word_entries:
            score = compute_score(dw, 'domain')
            word_entries[dw] = {'text': dw, 'type': 'domain', 'score': score}

    # 4c. QA短语 → qa 类型（剩余配额）
    max_total_words = 8000
    remaining = max_total_words - len(word_entries)
    if remaining > 0:
        qa_sorted = sorted(qa_phrases, key=lambda x: (-len(x), x))
        for phrase in qa_sorted:
            if phrase not in word_entries:
                score = compute_score(phrase, 'qa')
                word_entries[phrase] = {'text': phrase, 'type': 'qa', 'score': score}
                remaining -= 1
                if remaining <= 0:
                    break

    entry_list = list(word_entries.values())
    print(f"  候选词总量: {len(entry_list)} 个")
    for t in ('attraction', 'domain', 'qa'):
        cnt = sum(1 for e in entry_list if e['type'] == t)
        print(f"    - {t}: {cnt}")

    # 5. 构建全前缀索引
    print("\n[5/5] 构建全前缀索引...")
    prefix_index = build_full_prefix_index(entry_list, max_per_prefix=10)
    total_prefixes = len(prefix_index)
    total_entries = sum(len(v) for v in prefix_index.values())
    file_size_est = sum(len(k) + sum(len(e['text']) for e in v) for k, v in prefix_index.items()) * 0.05

    print(f"  前缀数: {total_prefixes}")
    print(f"  条目数: {total_entries}")
    print(f"  预估内存: {file_size_est:.0f} KB")

    # 输出
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(prefix_index, f, ensure_ascii=False, indent=2)
    file_size = os.path.getsize(OUTPUT_PATH) / 1024
    print(f"  输出: {OUTPUT_PATH}")
    print(f"  文件大小: {file_size:.1f} KB")

    # 同时保存扁平词表（用于后端子串回退匹配，不受 truncation 影响）
    all_words_path = os.path.join(STATIC_DATA_DIR, 'autocomplete_all_words.json')
    with open(all_words_path, 'w', encoding='utf-8') as f:
        # 按 score 降序保存所有词
        sorted_words = sorted(entry_list, key=lambda x: -x['score'])
        json.dump(sorted_words, f, ensure_ascii=False, indent=2)
    all_size = os.path.getsize(all_words_path) / 1024
    print(f"  扁平词表: {all_words_path}")
    print(f"  文件大小: {all_size:.1f} KB ({len(sorted_words)} 个独立词)")

    # 类型统计
    print("\n" + "-" * 60)
    print("索引统计")
    print("-" * 60)
    type_counts = defaultdict(int)
    for entries in prefix_index.values():
        for e in entries:
            type_counts[e['type']] += 1
    for k, v in sorted(type_counts.items()):
        print(f"  类型 {k}: {v} 条")

    # 采样展示
    print("\n采样查询效果:")
    test_queries = ['兵', '兵马', '大', '钟', '回', '城', '华', '朱', '塔', '俑',
                    '兵马俑', '大雁', '怎么', '门票']
    for q in test_queries:
        suggestions = prefix_index.get(q, [])
        if suggestions:
            texts = [f"{s['text']}({s['type']})" for s in suggestions[:5]]
            print(f"  '{q}' ({len(suggestions)}条) → {texts}")
        else:
            print(f"  '{q}' → (无匹配)")

    # 额外检查热门前缀是否存在
    print("\n热门单字前缀检查:")
    for ch in '兵马大钟回城华朱塔俑':
        if ch in prefix_index:
            cnt = len(prefix_index[ch])
            first = prefix_index[ch][0]['text']
            print(f"  '{ch}' → {cnt}条, 首条: {first}")
        else:
            print(f"  '{ch}' → 不存在!")

    print("\n完成!")


if __name__ == '__main__':
    main()
