# -*- coding: utf-8 -*-
"""
配置文件 - 西安市旅游智能检索系统
第一阶段：数据分析与预处理
"""

import os

# ==================== 路径配置 ====================
# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据目录
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# 景区结构化数据
ATTRACTION_CSV = os.path.join(DATA_DIR, "tupu_data8.csv")

# 游客问答数据
QA_CSV = os.path.join(DATA_DIR, "QAlist_XC_WGG.csv")

# 停用词表
STOPWORDS_FILE = os.path.join(DATA_DIR, "hit_stopwords.txt")

# 西安领域核心词表
DOMAIN_WORDS_FILE = os.path.join(DATA_DIR, "西安特有词汇词表.txt")

# ==================== 输出配置 ====================
# 输出目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "code", "output")

# 日志目录
LOG_DIR = os.path.join(PROJECT_ROOT, "code", "log")

# 日志文件
LOG_FILE = os.path.join(LOG_DIR, "data_analysis.log")

# ==================== 输出文件 ====================
# 清洗后的统一文档库
CLEANED_DOCUMENTS = os.path.join(OUTPUT_DIR, "cleaned_documents.json")

# 分词后的文档（供后续模块使用）
TOKENIZED_DOCUMENTS = os.path.join(OUTPUT_DIR, "tokenized_documents.json")

# 文档统计报告
DOCUMENT_STATISTICS = os.path.join(OUTPUT_DIR, "document_statistics.json")

# N-Gram统计结果
NGRAM_STATISTICS = os.path.join(OUTPUT_DIR, "ngram_statistics.json")

# 候选关键词池
KEYWORD_CANDIDATE_POOL = os.path.join(OUTPUT_DIR, "keyword_candidate_pool.json")

# ==================== CSV列名配置 ====================
# 景区数据字段（19列，第一列带双重BOM）
ATTRACTION_COLUMNS = [
    "景点", "评级", "地址", "官网", "电话", "公告", "票价", "简介",
    "开放时间", "优惠政策", "服务设施", "评分", "评价数", "交通",
    "地区", "热门程度", "好评程度", "情感取向", "sid"
]

# 景区数据中用于构建文档内容的文本字段
ATTRACTION_TEXT_FIELDS = ["景点", "地址", "公告", "票价", "简介",
                           "开放时间", "优惠政策", "服务设施", "交通", "地区"]

# 问答数据列数（1列问题 + 40列回答）
QA_QUESTION_COL = 0
QA_ANSWER_COLS = list(range(1, 41))  # 列1到列40

# ==================== 文档ID偏移 ====================
# 景区文档ID从1开始，问答文档ID从10001开始
QA_ID_OFFSET = 10000

# ==================== 分词配置 ====================
# N-Gram参数
TOP_UNIGRAM = 500       # 高频词保留数
TOP_BIGRAM = 300        # 高频Bigram保留数
TOP_TRIGRAM = 200       # 高频Trigram保留数

# 候选关键词池构建参数
CANDIDATE_TOP_UNIGRAM = 500
CANDIDATE_TOP_BIGRAM = 300
CANDIDATE_TOP_TRIGRAM = 200

# 统计报告
TOP_WORDS_COUNT = 100   # Top-N高频词

# ==================== 文本清洗配置 ====================
# HTML标签正则
HTML_TAG_PATTERN = r"<[^>]+>"

# URL正则
URL_PATTERN = r"https?://[^\s]+|www\.[^\s]+"

# 特殊符号（仅保留中文、英文、数字）
# 定义需要保留的字符集：中文字符、英文字母、数字、常用标点
KEEP_PATTERN = r"[^a-zA-Z0-9\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]"

# ==================== 编码检测 ====================
# 尝试的编码列表
ENCODINGS_TO_TRY = ["utf-8-sig", "utf-8", "gbk", "gb18030"]

# ==================== 第二阶段：分词系统配置 ====================

# 分词日志文件
SEGMENTATION_LOG_FILE = os.path.join(LOG_DIR, "tokenization.log")

# 分词词典构建参数
# 从tokenized_documents.json中提取高频词的最小频率阈值
MIN_WORD_FREQ_FOR_DICT = 3

# 分词结果输出文件
FMM_RESULT = os.path.join(OUTPUT_DIR, "fmm_result.json")
RMM_RESULT = os.path.join(OUTPUT_DIR, "rmm_result.json")
BMM_RESULT = os.path.join(OUTPUT_DIR, "bmm_result.json")
VITERBI_RESULT = os.path.join(OUTPUT_DIR, "viterbi_result.json")
NEW_WORDS_FILE = os.path.join(OUTPUT_DIR, "new_words.json")
SEGMENTATION_REPORT = os.path.join(OUTPUT_DIR, "segmentation_report.json")

# ==================== 分词器配置 ====================

# 新词发现参数
NWD_MIN_FREQ = 5           # 候选词最小出现频率
NWD_MIN_PMI = 3.0          # 最小PMI阈值
NWD_MIN_ENTROPY = 1.5      # 最小左右熵阈值
NWD_CANDIDATE_LENGTH = (2, 6)  # 候选词长度范围（2-6字）
NWD_TOP_K = 200            # 最多返回的新词数量

# 评测配置
EVAL_SAMPLE_SIZE = 500     # 评测抽样文档数
RANDOM_SEED = 42           # 随机种子，保证可复现

# 数字和英文字母正则
DIGIT_PATTERN = r"[0-9]+(?:\.[0-9]+)?"
ENGLISH_PATTERN = r"[a-zA-Z]+"

# 连续数字/英文/中文字符正则（用于预分割）
CONTINUOUS_DIGITS_PATTERN = r"[0-9]+(?:\.[0-9]+)*"
CONTINUOUS_ENGLISH_PATTERN = r"[a-zA-Z]+"

# ==================== 第三阶段：TF-IDF关键词抽取配置 ====================

# v2版本文件
VITERBI_RESULT_V2 = os.path.join(OUTPUT_DIR, "viterbi_result_v2.json")
DOMAIN_WORDS_FILE_V2 = os.path.join(DATA_DIR, "西安特有词汇词表_v2.txt")

# TF-IDF配置
TF_METHOD = "log"  # raw, normalized, log
TOP_K_KEYWORDS = 20
GLOBAL_TOP_K = 500

# TF-IDF输出文件
TF_STATISTICS = os.path.join(OUTPUT_DIR, "tf_statistics.json")
DF_STATISTICS = os.path.join(OUTPUT_DIR, "df_statistics.json")
IDF_STATISTICS = os.path.join(OUTPUT_DIR, "idf_statistics.json")
TFIDF_KEYWORDS = os.path.join(OUTPUT_DIR, "tfidf_keywords.json")
GLOBAL_KEYWORDS = os.path.join(OUTPUT_DIR, "global_keywords.json")
ENTITY_PROFILES = os.path.join(OUTPUT_DIR, "entity_tfidf_profiles.json")
TFIDF_EVALUATION = os.path.join(OUTPUT_DIR, "tfidf_evaluation_report.json")

# TF-IDF日志
TFIDF_LOG_FILE = os.path.join(LOG_DIR, "tfidf.log")

# 景区画像列表
ENTITY_LIST = ["兵马俑", "华清宫", "大雁塔", "钟楼", "鼓楼",
               "回民街", "陕西历史博物馆", "大唐不夜城", "华山", "西安城墙"]

# ==================== 第三阶段B：TextRank关键词抽取配置 ====================

# TextRank配置
TEXTRANK_WINDOW_SIZE = 4
TEXTRANK_WINDOW_STEP = 1  # 窗口滑动步长，>1可减少长文本图节点密度
TEXTRANK_DAMPING = 0.85
TEXTRANK_MAX_ITER = 50
TEXTRANK_CONVERGENCE = 1e-4
TEXTRANK_TOP_K = 20
TEXTRANK_GLOBAL_TOP_N = 500
TEXTRANK_MIN_FREQ = 3  # 低频词过滤
TEXTRANK_FUSE_TFIDF = True  # 是否与TF-IDF融合
TEXTRANK_FUSION_WEIGHT_TR = 0.7  # TextRank融合权重(0~1)，TF-IDF=1-此值

# TextRank输出文件
TEXTRANK_KEYWORDS = os.path.join(OUTPUT_DIR, "textrank_keywords.json")
TEXTRANK_GLOBAL = os.path.join(OUTPUT_DIR, "global_textrank_keywords.json")
TEXTRANK_ENTITY_PROFILES = os.path.join(OUTPUT_DIR, "entity_textrank_profiles.json")
TEXTRANK_EVALUATION = os.path.join(OUTPUT_DIR, "textrank_evaluation_report.json")
TEXTRANK_LOG_FILE = os.path.join(LOG_DIR, "textrank.log")

# ==================== 第三阶段C：关键词融合配置 ====================

# 融合权重
FUSION_WEIGHT_TFIDF = 0.6
FUSION_WEIGHT_TEXTRANK = 0.4
FUSION_TOP_K = 20
FUSION_GLOBAL_TOP_N = 500
FUSION_MIN_DOC_COUNT = 5  # 全局排行最低文档频率，过滤低频归一化满分词

# 归一化输出文件
NORMALIZED_TFIDF = os.path.join(OUTPUT_DIR, "normalized_tfidf.json")
NORMALIZED_TEXTRANK = os.path.join(OUTPUT_DIR, "normalized_textrank.json")

# 融合输出文件
FINAL_KEYWORDS = os.path.join(OUTPUT_DIR, "final_keywords.json")
GLOBAL_FINAL_KEYWORDS = os.path.join(OUTPUT_DIR, "global_final_keywords.json")
ENTITY_FUSION_PROFILES = os.path.join(OUTPUT_DIR, "entity_fusion_profiles.json")
FUSION_EVALUATION = os.path.join(OUTPUT_DIR, "fusion_evaluation_report.json")

# 融合日志
FUSION_LOG_FILE = os.path.join(LOG_DIR, "fusion.log")

# ==================== 第四阶段A：倒排索引配置 ====================
INDEX_MIN_DF = 1  # 最小文档频率过滤，<此值忽略
INDEX_USE_STOPWORDS = True  # 是否过滤停用词
INDEX_USE_DOMAIN_DICT = False  # 是否只保留词典中的词

# 输入文件
TOKENIZED_DOCUMENTS = os.path.join(OUTPUT_DIR, "tokenized_documents.json")

# 输出文件
INVERTED_INDEX = os.path.join(OUTPUT_DIR, "inverted_index.json")
TERM_DICTIONARY = os.path.join(OUTPUT_DIR, "term_dictionary.json")
DOCUMENT_LENGTH = os.path.join(OUTPUT_DIR, "document_length.json")
INDEX_STATISTICS = os.path.join(OUTPUT_DIR, "index_statistics.json")

# 日志
INDEX_LOG_FILE = os.path.join(LOG_DIR, "inverted_index.log")

# ==================== 第四阶段B：检索与排序引擎配置 ====================
SEARCH_TOP_K = 20
BM25_K1 = 1.5
BM25_B = 0.75
CHAMPION_TOP_N = 50
PHRASE_BONUS = 1.5
ENABLE_QUERY_EXPANSION = True
ENABLE_CHAMPION_LIST = True
SNIPPET_LENGTH = 100

# 输出文件
CHAMPION_LIST = os.path.join(OUTPUT_DIR, "champion_list.json")
SEARCH_TEST_RESULTS = os.path.join(OUTPUT_DIR, "search_test_results.json")
SEARCH_EVALUATION = os.path.join(OUTPUT_DIR, "search_evaluation_report.json")
SEARCH_LOG_FILE = os.path.join(LOG_DIR, "search_engine.log")

# ==================== 第五阶段A：朴素贝叶斯文本分类配置 ====================
NB_ALPHA = 1.0
NB_MAX_FEATURES = 3000
NB_TEST_SIZE = 0.2
NB_RANDOM_STATE = 42

# 类别
CATEGORIES = ["attraction", "food", "hotel", "transport", "shopping", "guide"]
CATEGORY_LABELS_CN = ["景区", "美食", "住宿", "交通", "购物", "攻略"]

# 输入文件
VITERBI_V2_PATH = os.path.join(OUTPUT_DIR, "viterbi_result_v2.json")

# 输出文件
PSEUDO_LABELS = os.path.join(OUTPUT_DIR, "pseudo_labels.json")
NAIVE_BAYES_MODEL = os.path.join(OUTPUT_DIR, "naive_bayes_model.json")
FEATURE_VOCABULARY = os.path.join(OUTPUT_DIR, "feature_vocabulary.json")
DOCUMENT_CATEGORIES = os.path.join(OUTPUT_DIR, "document_categories.json")
CATEGORY_DISTRIBUTION = os.path.join(OUTPUT_DIR, "category_distribution.json")
CATEGORY_STATISTICS = os.path.join(OUTPUT_DIR, "category_statistics.json")
CATEGORY_PROFILES = os.path.join(OUTPUT_DIR, "category_profiles.json")
CATEGORY_INDEX = os.path.join(OUTPUT_DIR, "category_index.json")
CLASSIFICATION_REPORT = os.path.join(OUTPUT_DIR, "classification_report.json")

# 日志
CLASSIFICATION_LOG_FILE = os.path.join(LOG_DIR, "classification.log")

# ==================== 第五阶段B：分类目录导航系统配置 ====================
CATEGORY_NAV_TOP_N = 20
CATEGORY_NAV_SUMMARY_MAX_LEN = 120
CATEGORY_NAV_KEYWORD_HIGHLIGHT = True
CATEGORY_NAV_PAGE_SIZE = 20
CATEGORY_NAV_DIR = os.path.join(OUTPUT_DIR, "category_nav")

# 输出文件
CATEGORY_NAV_DOCS = os.path.join(CATEGORY_NAV_DIR, "category_nav_docs.json")
CATEGORY_NAV_KEYWORDS = os.path.join(CATEGORY_NAV_DIR, "category_nav_keywords.json")
CATEGORY_NAV_SUMMARY = os.path.join(CATEGORY_NAV_DIR, "category_nav_summary.json")
CATEGORY_NAV_EVALUATION = os.path.join(CATEGORY_NAV_DIR, "category_nav_evaluation.json")
CATEGORY_NAV_LOG_FILE = os.path.join(LOG_DIR, "category_nav.log")

# 导航输入文件
CATEGORY_NAV_DOC_CATEGORIES = os.path.join(OUTPUT_DIR, "document_categories.json")
CATEGORY_NAV_CATEGORY_INDEX = os.path.join(OUTPUT_DIR, "category_index.json")
CATEGORY_NAV_CATEGORY_PROFILES = os.path.join(OUTPUT_DIR, "category_profiles.json")
CATEGORY_NAV_VITERBI = os.path.join(OUTPUT_DIR, "viterbi_result_v2.json")
CATEGORY_NAV_CLEANED_DOCS = os.path.join(OUTPUT_DIR, "cleaned_documents.json")
CATEGORY_NAV_FINAL_KEYWORDS = os.path.join(OUTPUT_DIR, "final_keywords.json")
CATEGORY_NAV_CATEGORY_DISTRIBUTION = os.path.join(OUTPUT_DIR, "category_distribution.json")

# ==================== 第六阶段：K-Means聚类与二次导航配置 ====================
CLUSTER_SEARCH_TOP_N = 100
CLUSTER_K_AUTO = True
CLUSTER_DEFAULT_K = 5
CLUSTER_RANDOM_STATE = 42
CLUSTER_N_INIT = 10
CLUSTER_MAX_ITER = 300
CLUSTER_MIN_DF = 1
CLUSTER_MAX_DF = 0.9
CLUSTER_LABEL_TOP_N = 3
CLUSTER_DISPLAY_DOCS = 5  # CLI每簇显示文档数
CLUSTER_SUMMARY_LEN = 80

# 输出文件
DOCUMENT_CLUSTERS = os.path.join(OUTPUT_DIR, "document_clusters.json")
CLUSTER_PROFILES = os.path.join(OUTPUT_DIR, "cluster_profiles.json")
CLUSTER_NAVIGATION = os.path.join(OUTPUT_DIR, "cluster_navigation.json")
CLUSTER_STATISTICS = os.path.join(OUTPUT_DIR, "cluster_statistics.json")
CLUSTER_EVALUATION = os.path.join(OUTPUT_DIR, "cluster_evaluation.json")

# 输入文件（已有）
FINAL_KEYWORDS_PATH = os.path.join(OUTPUT_DIR, "final_keywords.json")
TFIDF_KEYWORDS_PATH = os.path.join(OUTPUT_DIR, "tfidf_keywords.json")
VITERBI_V2_PATH = os.path.join(OUTPUT_DIR, "viterbi_result_v2.json")
CLEANED_DOCUMENTS_PATH = os.path.join(OUTPUT_DIR, "cleaned_documents.json")

# 日志
CLUSTER_LOG_FILE = os.path.join(LOG_DIR, "cluster.log")

# ==================== 第八阶段：知识图谱配置 ====================
KG_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "knowledge_graph")
KG_DEPENDENCY_CLEAN = os.path.join(KG_OUTPUT_DIR, "dependency_clean.json")
KG_ENTITY_DICT = os.path.join(KG_OUTPUT_DIR, "entity_dictionary.json")
KG_GRAPH = os.path.join(KG_OUTPUT_DIR, "knowledge_graph.json")
KG_STATISTICS = os.path.join(KG_OUTPUT_DIR, "knowledge_statistics.json")
KG_LOG_FILE = os.path.join(LOG_DIR, "knowledge_graph.log")

# 知识图谱构建参数
KG_MIN_SUPPORT_DOCS = 2        # 最少支持文档数（边过滤）
KG_MIN_CO_OCCUR_FREQ = 3       # 最小共现频率
KG_MIN_ENTITY_KEYWORD_SCORE = 0.3  # 实体关键词最低融合分
KG_MAX_NEIGHBORS_DISPLAY = 30  # 单实体可视化最大邻居数
KG_SUBGRAPH_MAX_NODES = 50     # 子图最大节点数
