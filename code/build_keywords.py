# -*- coding: utf-8 -*-
"""
西安旅游 · 热门关键词提取脚本 v2
===================================
数据来源：tupu_data8.csv（景区官方介绍）
分词方式：jieba 分词 + 西安特有词汇词表_v2.txt（自定义词典）
权重计算：TF-IDF + 核心地标词 Boost
输出文件：hot_keywords.json（供前端 ECharts 词云使用）

用法：
    python build_keywords.py
"""

import json
import math
import re
import os
from collections import defaultdict, Counter

# ============================================================
# 1. 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, '..', 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'web_app', 'static', 'data')

CSV_PATH = os.path.join(DATA_DIR, 'tupu_data8.csv')
WORDLIST_PATH = os.path.join(DATA_DIR, '西安特有词汇词表_v2.txt')
STOPWORDS_PATH = os.path.join(DATA_DIR, 'hit_stopwords.txt')
OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'hot_keywords.json')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. 加载数据
# ============================================================
def load_documents(csv_path):
    """读取CSV，提取景点名称(title)和简介(content)"""
    import pandas as pd
    df = pd.read_csv(csv_path, encoding='utf-8')
    docs = []
    for _, row in df.iterrows():
        title = str(row.get('景点', '')).strip()
        content = str(row.get('简介', '')).strip()
        if not content or content in ('nan', ''):
            continue
        full_text = (title + '。' + content) if title and title != 'nan' else content
        docs.append({'title': title if title and title != 'nan' else '', 'content': full_text})
    print(f"[INFO] 加载文档: {len(docs)} 篇")
    return docs


def load_stopwords(path):
    """加载停用词表"""
    stopwords = set()
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            w = line.strip()
            if w:
                stopwords.add(w)
    # 扩展停用词
    extra = {
        '来得及','怎么办','香港','时间','怎么','如何','可以','需要',
        '比较','应该','能够','这个','那个','什么','哪里','多久',
        '多少','还是','因为','所以','但是','如果','可能','没有',
        '不是','非常','特别','一般','还有','已经','之后','之前',
        '欢迎','建议','推荐','攻略','参观','游玩','游览','前往','位于',
        '著名','重要','主要','全国','这里','其中','以上','以下',
        '左右','约','需','可','请','很多','成为','不同','组成','当地',
        '时期','游客','游客','修建','建筑','文化','景区','遗址','休闲',
        '历史','中国','体验','展示','唐代','主题','艺术','广场','地方',
        '特色','娱乐','区域','旅游','世界','建于','园区',
        '你好','请问','谢谢','不用','不客气','您好',
        '小时左右','岁以上老人','可以直接','可以选择',
        '怎么安排','如何安排','推荐一下','请问兵马俑','想去兵马俑',
        '站下其他','站到兵马俑','月日月日',
        '一般','一些','可以','比较','非常','以及','具有','还是',
        '之一','元','公里','米','平方米','件','个','座','处','条',
        '面积','门票','票价','价格','开放','电话','地址','官网',
        '公告','交通','公交','地铁','自驾','路线',
        '一处','一位','开始','当时','唐代','明代','清代','位于',
        '至今','闻名','分为','面积约','周围','保存','出土',
        '陈列','形成','被誉为','被称为','称之为','不可',
        '打造','成为','融合','感受','欣赏','领略',
    }
    stopwords.update(extra)
    print(f"[INFO] 停用词: {len(stopwords)} 个")
    return stopwords


# ============================================================
# 3. 分词（jieba + 自定义词典）
# ============================================================
def init_jieba(wordlist_path):
    """初始化 jieba，加载自定义词典"""
    import jieba
    
    # 读取 v2 词表
    extra_words = []
    with open(wordlist_path, 'r', encoding='utf-8') as f:
        for line in f:
            w = line.strip()
            if w and len(w) >= 2:
                jieba.add_word(w, freq=100, tag='n')
                extra_words.append(w)
    
    # 核心词额外提升权重
    core_boost = [
        '兵马俑','华清宫','华清池','大雁塔','小雁塔','钟楼','鼓楼',
        '西安城墙','明城墙','大唐不夜城','大唐芙蓉园','大明宫',
        '陕西历史博物馆','西安碑林博物馆','回民街','永兴坊',
        '秦始皇陵','秦始皇帝陵','骊山','钟鼓楼','长恨歌',
        '秦岭','大唐西市博物馆','西安博物院','半坡博物馆',
        '西安钟楼','西安鼓楼','西安古城墙',
    ]
    for w in core_boost:
        jieba.add_word(w, freq=500, tag='n')
    
    print(f"[INFO] 自定义词典: {len(extra_words)} 个词")
    return jieba


def segment_documents(docs, jieba, stopwords):
    """对所有文档进行分词"""
    # 编译正则：只保留中文字符和少数标点
    clean_pat = re.compile(r'[^\u4e00-\u9fff]')
    
    all_tokens = []
    for doc in docs:
        text = doc['content']
        # 清洗：去除标点和英文字符，避免噪声
        text = clean_pat.sub(' ', text)
        # jieba 分词
        words = jieba.lcut(text)
        # 过滤
        tokens = []
        for w in words:
            w = w.strip()
            if not w or len(w) <= 1:
                continue
            if w in stopwords:
                continue
            tokens.append(w)
        all_tokens.append(tokens)
    
    return all_tokens


# ============================================================
# 4. TF-IDF + 核心词 Boost
# ============================================================
def compute_tfidf(docs_tokens, boost_words=None):
    """计算 TF-IDF"""
    if boost_words is None:
        boost_words = set()
    
    n_docs = len(docs_tokens)
    df = defaultdict(int)       # document frequency
    tf_list = []                # per-doc term frequency
    
    for doc_tokens in docs_tokens:
        counter = Counter(doc_tokens)
        tf_list.append(counter)
        for w in counter:
            df[w] += 1
    
    word_scores = defaultdict(float)
    for counter in tf_list:
        doc_total = sum(counter.values())
        if doc_total == 0:
            continue
        for word, count in counter.items():
            tf_val = math.log(1 + count) / math.log(1 + doc_total)
            idf_val = math.log((n_docs + 1) / (df[word] + 1)) + 1
            score = tf_val * idf_val
            if word in boost_words:
                score *= 4.0  # 核心地标词 4x boost
            word_scores[word] += score
    
    return word_scores, df


# ============================================================
# 5. 过滤与输出
# ============================================================
def main():
    # 修复 Windows 控制台编码
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("=" * 60)
    print("西安旅游 · 热门关键词提取 v2")
    print("=" * 60)
    
    # 1. 加载文档
    print("\n[1/6] 加载文档...")
    docs = load_documents(CSV_PATH)
    
    # 2. 加载停用词
    print("\n[2/6] 加载停用词...")
    stopwords = load_stopwords(STOPWORDS_PATH)
    
    # 3. 初始化 jieba
    print("\n[3/6] 初始化 jieba 分词...")
    jieba = init_jieba(WORDLIST_PATH)
    
    # 4. 分词
    print("\n[4/6] 分词中...")
    docs_tokens = segment_documents(docs, jieba, stopwords)
    total_tokens = sum(len(t) for t in docs_tokens)
    unique_tokens = len(set(w for t in docs_tokens for w in t))
    print(f"  总词数: {total_tokens}")
    print(f"  唯一词数: {unique_tokens}")
    
    # 5. TF-IDF
    print("\n[5/6] 计算 TF-IDF...")
    titles = [d['title'] for d in docs if d['title']]
    boost_words = set(titles)
    core_boost = [
        '兵马俑','华清宫','华清池','大雁塔','小雁塔','钟楼','鼓楼',
        '西安城墙','明城墙','大唐不夜城','大唐芙蓉园','大明宫',
        '陕西历史博物馆','西安碑林博物馆','回民街','永兴坊',
        '秦始皇陵','秦始皇帝陵','骊山','钟鼓楼','长恨歌',
        '秦岭','大唐西市博物馆','西安博物院','半坡博物馆','西安钟楼',
    ]
    for w in core_boost:
        boost_words.add(w)
    print(f"  核心地标词 (boost 3x): {len(boost_words)} 个")
    
    word_scores, df = compute_tfidf(docs_tokens, boost_words)
    
    # 6. 过滤
    print("\n[6/6] 过滤并输出...")
    filtered = []
    for word, score in word_scores.items():
        if len(word) <= 1:
            continue
        if df[word] < 2:
            continue
        if word in stopwords:
            continue
        # 去除包含数字/字母的噪声词
        if re.search(r'[0-9a-zA-Z]', word):
            continue
        # 去除通用词（出现在绝大部分文档中的词）
        if df[word] > len(docs) * 0.3:
            continue
        # === 去除高频通用词（不具西安地域特征的通用描述词） ===
        common_generic = {
            # 量词/代词
            '一座','一位','一处','一条','一家','一个','两个','一层','一片','一块','一体','一','之',
            # 通用动词
            '位于','建于','始建于','始建','称为','可分为','而建','建有','设有','展出',
            '陈列','发现','打造','融合','感受','欣赏','领略','展示','展现','了解',
            '看到','拍照','学习','探索','放松','观赏','拥有','可见','显得','属于',
            '改造','建造','建设','构成','组成','包括','分为','形成','进行',
            '占地','得名','又称','原名','便是','这是','而成','以内','之内',
            '保存','保护','收藏','出土','好去处','地处','为主','变为','用作','用作','作为',
            '距今','相连','相通','连接','培育','适合','依托',
            # 通用名词
            '建筑','文化','景区','遗址','休闲','历史','中国','体验','展示',
            '唐代','主题','艺术','广场','地方','特色','娱乐','区域','旅游',
            '世界','园区','博物馆','公园','佛教','教育','动物','城市','中心',
            '景色','设施','古代','收藏','环境','生活','景观','互动','道教',
            '年间','瀑布','丰富','景点','文物','大型','国家','多个','设计',
            '之地','之间','整个','自然','儿童','纪念','场景','现代','生态',
            '较大','温泉','纪念馆','公元','雕塑','功能','核心','规模',
            '工程','项目','整体','组成部分','基地','风格','传统','国际',
            '著名','重要','主要','全国','当地','时期','人们','市民','游人',
            '游客','魅力','有名','美景','美食','风情','艺术馆','美术馆',
            '展厅','展馆','展示区','作品','艺术品','研究','专业','科技',
            '航空','健身','运动','游乐','乐园','度假',
            '馆内','园内','区内','城内','室外','院内',
            '众多','湿地','民俗','表演','海拔','科普','城墙','城池',
            '海洋','森林公园','寺庙','寺院','农业','林木','发展',
            '观赏','展出','山水','树木','植物','花卉',
            '展览','风景','森林','星空','故事','大学','胜地',
            '打卡','创意','校区','都市','风景区','建成','内有','现存',
            # 方向/位置
            '东侧','西侧','两侧','东南','东北','西南','西北','南路','北路',
            '东路','西路','南门','北门','东门','西门','附近','周边','里面',
            '境内','毗邻','环绕','之间','周围',
            # 时间
            '目前','现在','如今','多年','历代','当时','距今','至今','开始',
            '至今','最后','最早','首次','同时',
            # 形容词/修饰语
            '十分','非常','比较','优美','秀丽','壮观','震撼','古朴','茂盛',
            '天然','独特','唯一','梦幻','鲜明','有名',
            '一座','一处','一位','一条','一家',
            '可以','能够','应该','需要','可能','没有','不是',
            '开始','成为','很多','不同','位于',
        }
        if word in common_generic:
            continue
        # 单字词（已在前面过滤，作为双重保障）
        if len(word) <= 1:
            continue
        filtered.append((word, round(score, 4)))
    
    filtered.sort(key=lambda x: -x[1])
    filtered = filtered[:200]
    
    # 输出 JSON
    result = [{"word": w, "score": s} for w, s in filtered]
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"\n  输出: {OUTPUT_PATH}")
    print(f"  关键词: {len(result)} 个")
    
    print("\n" + "-" * 60)
    print("Top 60 热门关键词")
    print("-" * 60)
    for i, (w, s) in enumerate(filtered[:60], 1):
        marker = " ★" if w in core_boost else ""
        print(f"  {i:3d}. {w:<16s}  {s:.2f}{marker}")
    
    print("\n完成!")


if __name__ == '__main__':
    main()
