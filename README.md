# 长安·西安 — 西安旅游智能检索系统

> **十三朝古都 · 智能旅游检索**  
> 基于 BM25 全文检索的多阶段中文信息检索系统，融合中文分词、关键词抽取、文本分类、K-Means 聚类、知识图谱、智能行程规划等 NLP 技术，为西安旅游提供一站式的智能搜索服务。

---

## 📋 项目概述

本项目是一个面向西安旅游场景的**智能信息检索系统**，从原始结构化数据和问答数据出发，经过完整的 8 阶段流水线处理，最终提供 Web 端搜索服务和丰富的交互功能。

**核心功能：**
- 中文分词（FMM / RMM / BMM / Viterbi）
- TF-IDF + TextRank 关键词抽取与融合
- 倒排索引与 BM25 排序检索
- 朴素贝叶斯文本分类（景区/美食/住宿/交通/购物/攻略）
- K-Means 聚类主题导航
- 知识图谱实体关系查询
- 智能行程规划（意图解析 + 空间聚类）
- 高德地图景点定位
- 搜索词自动补全
- 词云与聚类图表可视化

---

## 🏗️ 系统架构（八阶段流水线）

```
原始数据 ──► 第一阶：数据清洗与预处理 ──► 第二阶：中文分词 ──► 第三阶：关键词抽取 ──►
  第四阶：倒排索引 & BM25检索 ──► 第五阶：文本分类 & 目录导航 ──►
  第六阶：K-Means聚类 ──► 第八阶：知识图谱 ──► Web 搜索服务
```

### 第一阶段：数据分析与预处理

| 文件 | 功能 |
|------|------|
| `data_analysis.py` | 读取原始景区 CSV 和问答 CSV，进行文本清洗（去 HTML 标签、URL、特殊符号），构建统一结构化文档库 |
| `check_image.py` | 检查背景图片文件是否存在 |
| `config.py` | **全局配置文件**，包含所有路径、参数、输出文件定义 |

**数据输入：**
- `data/tupu_data8.csv` — 西安景区结构化数据（19 个字段：景点、评级、票价、简介、评分等）
- `data/QAlist_XC_WGG.csv` — 游客问答数据（1 问题列 + 40 回答列）
- `data/hit_stopwords.txt` — 停用词表
- `data/西安特有词汇词表.txt` — 西安领域核心词表（v1）
- `data/西安特有词汇词表_v2.txt` — 扩展领域词表（含新词回灌）

**数据输出：**
- `output/cleaned_documents.json` — 清洗后的统一文档库（含景区文档 + 问答文档）
- `output/document_statistics.json` — 文档统计报告

### 第二阶段：中文分词

| 文件 | 功能 |
|------|------|
| `tokenizer.py` | **XiAnTokenizer** — 实现正向最大匹配(FMM)、逆向最大匹配(RMM)、双向最大匹配(BMM)三种分词算法 |
| `viterbi.py` | **ViterbiTokenizer** — 基于 N-Gram 语言模型 + Viterbi 动态规划的最优路径分词 |
| `language_model.py` | **NGramLanguageModel** — N-Gram 语言模型，用于 Viterbi 分词的概率计算 |
| `new_word_discovery.py` | **NewWordDiscoverer** — 基于 PMI（点互信息）+ 左右熵的统计新词发现 |
| `feed_new_words.py` | 将发现的新词自动回灌到领域词表（v2），实现领域词典迭代更新 |
| `analyze_new_words.py` | 分析新词发现结果，输出统计报告 |
| `run_segmentation.py` | 第二阶段主入口：分别执行 FMM、RMM、BMM、Viterbi 四种分词，输出评测报告 |

**输出：**
- `output/fmm_result.json`, `rmm_result.json`, `bmm_result.json` — 三种匹配算法分词结果
- `output/viterbi_result.json`, `viterbi_result_v2.json` — Viterbi 分词结果（v1 和 v2 词表）
- `output/new_words.json` — 发现的新词列表
- `output/segmentation_report.json` — 分词评测报告
- `output/term_dictionary.json` — 分词词典

### 第三阶段：关键词抽取（TF-IDF + TextRank + 融合）

| 文件 | 功能 |
|------|------|
| `tfidf.py` | **TFIDFExtractor** — 基于 TF-IDF 的关键词抽取（支持 raw/normalized/log 三种 TF 计算方式） |
| `textrank.py` | **TextRankExtractor** — 基于 TextRank 图排序算法的关键词抽取（滑动窗口 + 共现图） |
| `keyword_fusion.py` | **KeywordFusion** — TF-IDF 与 TextRank 分数归一化后加权融合（0.6 TF-IDF + 0.4 TextRank） |
| `keyword_profile.py` | **KeywordProfiler** — 基于融合关键词构建景区画像 |
| `build_keywords.py` | 构建候选关键词池（高频词 + 领域词 + Bigram + Trigram） |
| `run_tfidf.py` | TF-IDF 关键词抽取主入口 |
| `run_textrank.py` | TextRank 关键词抽取主入口 |
| `run_fusion.py` | 关键词融合主入口 |

**输出：**
- `output/tfidf_keywords.json` — TF-IDF 关键词
- `output/textrank_keywords.json` — TextRank 关键词
- `output/final_keywords.json` — 融合关键词
- `output/global_keywords.json` / `global_final_keywords.json` — 全局关键词排行
- `output/entity_tfidf_profiles.json` / `entity_textrank_profiles.json` / `entity_fusion_profiles.json` — 十大景区画像
- `output/tfidf_evaluation_report.json` / `textrank_evaluation_report.json` / `fusion_evaluation_report.json` — 评测报告

### 第四阶段：倒排索引与 BM25 检索引擎

| 文件 | 功能 |
|------|------|
| `inverted_index.py` | **InvertedIndexBuilder** — 构建倒排索引（词项 → 文档列表）、词项词典、文档长度统计 |
| `index_statistics.py` | **IndexStatistics** — 索引统计（文档数、平均长度、词项分布） |
| `ranking.py` | **BM25Ranker** — 标准 BM25 排序算法实现（带 IDF 缓存） |
| `search_engine.py` | **SearchEngine** — 搜索引擎核心：查询分词、倒排召回、Champion List、查询扩展、短语检索、布尔检索、BM25 排序、重排序 |
| `search_evaluation.py` | 搜索引擎评测模块，包含 20 个标准测试查询 |
| `run_index.py` | 倒排索引构建主入口 |
| `run_search.py` | 检索引擎主入口（交互式搜索 + 评测 + 输出保存） |

**关键技术特性：**
- **长词前缀扩展**：`兵马俑怎么` → 额外召回 `兵马俑` 的文档
- **查询扩展**：基于全局关键词的高频共现词扩展
- **Champion List**：每个词项保留 TF 最高的 Top-N 文档加速检索
- **业务重排序**：景区文档 ×2.5、标题匹配 ×2.0、实体匹配 ×2.0
- **短语加分**：连续词序列匹配额外加分

**输出：**
- `output/inverted_index.json` — 倒排索引
- `output/term_dictionary.json` — 词项词典
- `output/document_length.json` — 文档长度
- `output/index_statistics.json` — 索引统计
- `output/champion_list.json` — 冠军列表
- `output/search_test_results.json` / `search_evaluation_report.json` — 评测结果

### 第五阶段：文本分类与目录导航

| 文件 | 功能 |
|------|------|
| `naive_bayes.py` | **NaiveBayesClassifier** — 多项式朴素贝叶斯文本分类器（拉普拉斯平滑、对数概率、特征选择） |
| `classification_evaluation.py` | 分类评测模块（精确率、召回率、F1） |
| `run_classification.py` | 分类主入口 |
| `category_builder.py` | **CategoryBuilder** — 分类目录索引构建（每类文档列表 + 关键词画像） |
| `category_navigation.py` | **CategoryNavigator** — 分类目录导航系统 |
| `cluster_navigation.py` | **ClusterNavigationBuilder** — 聚类二次导航构建器 |
| `run_category_navigation.py` | 分类导航 CLI 交互式主入口 |

**6 大分类：**
| 分类 Key | 名称 | 说明 |
|----------|------|------|
| `attraction` | 景区 | 景点、博物馆、历史遗迹 |
| `food` | 美食 | 西安特色小吃、餐厅 |
| `hotel` | 住宿 | 酒店、民宿 |
| `transport` | 交通 | 公共交通、出行 |
| `shopping` | 购物 | 商业区、特产 |
| `guide` | 攻略 | 旅游攻略、游记 |

**输出：**
- `output/naive_bayes_model.json` — 分类模型
- `output/document_categories.json` — 文档分类结果
- `output/category_index.json` — 分类索引
- `output/category_profiles.json` — 分类关键词画像
- `output/classification_report.json` — 分类评测报告

### 第六阶段：K-Means 聚类与二次导航

| 文件 | 功能 |
|------|------|
| `clustering.py` | **ClusterEngine** — K-Means 聚类引擎（自动确定 K 值、TF-IDF 向量化、聚类、标签生成） |
| `cluster_navigation.py` | **ClusterNavigationBuilder** — 聚类导航构建器 |
| `run_clustering.py` | 聚类主入口（交互式 CLI 聚类演示） |

**输出：**
- `output/document_clusters.json` — 文档聚类结果
- `output/cluster_profiles.json` — 聚类画像（含主题标签和关键词）
- `output/cluster_navigation.json` — 聚类导航数据
- `output/cluster_statistics.json` / `cluster_evaluation.json` — 统计与评测

### 第八阶段：知识图谱

| 文件 | 功能 |
|------|------|
| `dependency_parser.py` | **DependencyParser** — 依存句法解析（从问答数据中提取主谓宾三元组） |
| `knowledge_graph_builder.py` | **KnowledgeGraphBuilder** — 知识图谱构建器：整合依存三元组、分类结果、聚类结果、关键词等，构建实体-关系网络 |
| `geocode_attractions.py` | 景区地理编码（获取景点经纬度） |
| `run_knowledge_graph.py` | 知识图谱构建主入口 |

**输出：**
- `output/knowledge_graph/dependency_clean.json` — 依存句法三元组
- `output/knowledge_graph/entity_dictionary.json` — 实体词典
- `output/knowledge_graph/knowledge_graph.json` — 知识图谱（节点 + 边）
- `output/knowledge_graph/knowledge_statistics.json` — 图谱统计

### 辅助工具模块

| 文件 | 功能 |
|------|------|
| `utils.py` | 通用工具函数：文本清洗、文件编码检测、分词、词频统计、N-Gram 统计、JSON 读写 |
| `evaluation.py` | 通用评测基类 |
| `fusion_evaluation.py` | 关键词融合评测 |
| `tfidf.py` | TF-IDF 关键词抽取核心算法 |
| `build_autocomplete_index.py` | 构建搜索自动补全前缀索引 |
| `build_geo_index.py` | 构建景区地理坐标索引 |
| `check_image.py` | 检查图片资源 |
| `data_analysis.py` | 第一阶段数据清洗与分析 |

---

## 🌐 Web 端搜索服务

### 后端

| 文件 | 功能 |
|------|------|
| `web_app/app.py` | **Flask 主应用** — 路由定义、页面渲染、API 接口（搜索、分类、关键词、自动补全、文档详情、行程规划、知识图谱） |
| `web_app/config.py` | **Web 配置** — 继承主配置，覆盖 Web 特定参数（PAGE_SIZE、FLASK_HOST、PORT 等） |
| `web_app/search_module.py` | **SearchModule** — 搜索逻辑核心：加载所有数据、分词、倒排召回、BM25 排序、分类/聚类过滤、重排序、自动补全 |
| `web_app/knowledge_api.py` | **KnowledgeGraphAPI** — 知识图谱 API 封装：实体查询、子图查询（BFS 遍历）、实体模糊搜索 |
| `web_app/itinerary_planner.py` | **智能行程规划器** — 意图解析（天数/偏好/实体提取）→ 锚点召回 → 智能填充 → 空间聚类 → 时间轴分配 |
| `web_app/run_no_debug.py` | 生产环境启动脚本（debug=False，避免 watchdog 重启） |

### API 接口一览

| 端点 | 方法 | 功能 |
|------|------|------|
| `/` | GET | 首页（分类导航 + 词云 + 热门推荐） |
| `/search` | GET/POST | 搜索页面（支持 query、category、cluster、page 参数） |
| `/api/search` | POST | JSON 搜索 API |
| `/api/categories` | GET | 分类导航数据 |
| `/api/keywords` | GET | 全局关键词 |
| `/api/autocomplete` | POST | 搜索自动补全（前缀匹配 + 子串回退） |
| `/api/document/<id>` | GET | 文档详情 |
| `/api/itinerary_planner` | POST | 智能行程规划（自然语言输入 → 结构化多日行程） |
| `/api/knowledge` | GET | 知识图谱实体查询 |
| `/api/knowledge/subgraph` | GET | 知识图谱子图查询（`?entity=兵马俑&depth=2`） |
| `/api/knowledge/search` | GET | 实体模糊搜索 |
| `/api/knowledge/statistics` | GET | 图谱统计信息 |

### 前端

| 文件 | 功能 |
|------|------|
| `web_app/templates/index.html` | **首页模板** — 分类导览卡片、ECharts 词云、热门推荐标签 |
| `web_app/templates/results.html` | **搜索结果页模板** — 分类/聚类筛选、高德地图、结果列表、分页、弹窗 |
| `web_app/static/css/style.css` | **全局样式** — 1680 行，"数字敦煌"暗色主题风格 |
| `web_app/static/js/main.js` | **前端交互逻辑** — 页面栈导航（面包屑/返回/首页）、词云渲染、聚类图表、知识图谱可视化、自动补全、地图打点 |
| `web_app/static/lib/echarts.min.js` | ECharts 图表库 |
| `web_app/static/lib/echarts-wordcloud.min.js` | ECharts 词云插件 |
| `web_app/static/img/bg.png` | 背景图片 |
| `web_app/static/data/autocomplete_index.json` | 自动补全前缀索引 |
| `web_app/static/data/autocomplete_all_words.json` | 自动补全扁平词表（子串回退用） |
| `web_app/static/data/hot_keywords.json` | 热门关键词数据 |

---

## 🎨 设计风格

- **主题**："数字敦煌"暗色复古风
- **配色**：深色背景 + 金色/琥珀色点缀
- **字体**：Noto Serif SC（标题衬线体）+ Noto Sans SC（正文无衬线体）
- **视觉元素**：大字号留白、线性图标、毛玻璃效果卡片

---

## 🚀 快速启动

### 环境要求
- Python 3.10+
- Flask
- scikit-learn, numpy, tqdm, jieba

### 安装依赖

```bash
pip install flask scikit-learn numpy tqdm jieba
```

### 运行流程

**1. 离线处理流程（按阶段顺序执行）：**

```bash
cd code

# 第一阶段：数据清洗
python data_analysis.py

# 第二阶段：中文分词
python run_segmentation.py

# 第三阶段：关键词抽取
python run_tfidf.py
python run_textrank.py
python run_fusion.py

# 第四阶段：索引与检索
python run_index.py
python run_search.py

# 第五阶段：文本分类
python run_classification.py
python run_category_navigation.py

# 第六阶段：聚类
python run_clustering.py

# 第八阶段：知识图谱
python run_knowledge_graph.py

# 构建辅助索引
python build_autocomplete_index.py
python build_geo_index.py
```

**2. 启动 Web 服务：**

```bash
cd code/web_app
python run_no_debug.py
```

访问 `http://localhost:5000`

### 配置修改
编辑 `code/config.py`（全局配置）或 `code/web_app/config.py`（Web 配置）调整参数。

---

## 📁 完整文件清单

### 数据文件（`data/`）
| 文件 | 说明 |
|------|------|
| `tupu_data8.csv` | 西安景区结构化数据（19 列） |
| `tupu_data8_with_geo.csv` | 带地理坐标的景区数据 |
| `QAlist_XC_WGG.csv` | 游客问答数据（1 问 + 40 答） |
| `hit_stopwords.txt` | 哈工大停用词表 |
| `西安特有词汇词表.txt` | 西安领域词表 v1 |
| `西安特有词汇词表_v2.txt` | 西安领域词表 v2（含新词回灌） |

### 核心代码（`code/`）— 56 个 .py 文件

**第一阶段（数据清洗）：**
`data_analysis.py`, `check_image.py`, `config.py`

**第二阶段（分词）：**
`tokenizer.py`, `viterbi.py`, `language_model.py`, `new_word_discovery.py`, `feed_new_words.py`, `analyze_new_words.py`, `run_segmentation.py`

**第三阶段（关键词抽取）：**
`tfidf.py`, `textrank.py`, `keyword_fusion.py`, `keyword_profile.py`, `build_keywords.py`, `run_tfidf.py`, `run_textrank.py`, `run_fusion.py`

**第四阶段（索引与检索）：**
`inverted_index.py`, `index_statistics.py`, `ranking.py`, `search_engine.py`, `search_evaluation.py`, `run_index.py`, `run_search.py`

**第五阶段（分类与导航）：**
`naive_bayes.py`, `classification_evaluation.py`, `run_classification.py`, `category_builder.py`, `category_navigation.py`, `run_category_navigation.py`

**第六阶段（聚类）：**
`clustering.py`, `cluster_navigation.py`, `run_clustering.py`

**第八阶段（知识图谱）：**
`dependency_parser.py`, `knowledge_graph_builder.py`, `geocode_attractions.py`, `run_knowledge_graph.py`

**辅助工具：**
`utils.py`, `evaluation.py`, `fusion_evaluation.py`, `build_autocomplete_index.py`, `build_geo_index.py`, `_check_auto.py`, `_check_auto2.py`, `_test_rerank.py`

**Web 应用（`web_app/`）：**
`app.py`, `config.py`, `search_module.py`, `knowledge_api.py`, `itinerary_planner.py`, `run_no_debug.py`

### 前端（`web_app/static/`）
| 文件 | 说明 |
|------|------|
| `css/style.css` | 全局样式表（1680 行） |
| `js/main.js` | 前端交互脚本（1441 行） |
| `lib/echarts.min.js` | ECharts 5.4.3 |
| `lib/echarts-wordcloud.min.js` | 词云插件 2.1.0 |
| `img/bg.png` | 背景图片 |
| `data/autocomplete_index.json` | 自动补全前缀索引 |
| `data/autocomplete_all_words.json` | 自动补全全部词表 |
| `data/hot_keywords.json` | 热搜关键词 |

### 数据输出（`code/output/`）— 65 个 JSON 文件
覆盖各阶段的中间和最终结果（索引、词典、关键词、分类、聚类、图谱等）。

### 日志（`code/log/`）
各模块运行日志文件。

---

## 🧩 关键算法与特色

| 技术 | 说明 |
|------|------|
| **FMM/RMM/BMM** | 基于词典的最大匹配中文分词，BMM 通过词数/单字数/OOV 数择优 |
| **Viterbi 分词** | 基于 N-Gram 语言模型的 DAG + 动态规划最优路径分词 |
| **新词发现** | PMI 凝固度 + 左右熵边界自由度统计发现 |
| **TF-IDF** | 支持 raw/normalized/log 三种 TF 加权方式 |
| **TextRank** | 滑动窗口共现图 + PageRank 迭代，可与 TF-IDF 融合 |
| **BM25** | 标准 BM25 排序公式（k1=1.5, b=0.75） |
| **朴素贝叶斯** | 多项式 NB + 拉普拉斯平滑 + 对数概率（防下溢） |
| **K-Means** | 自动确定 K 值、Sihouette/CH/DB 指标评估 |
| **知识图谱** | 依存句法三元组 + 多源实体融合，BFS 子图查询 |
| **行程规划** | NLP 意图解析 + BM25 锚点召回 + Haversine 空间聚类 |
| **自动补全** | 前缀索引 O(1) 匹配 + 子串回退 + 分类过滤 |
| **页面栈导航** | 前端 sessionStorage + 面包屑 + 返回/首页按钮 |

---

## 📊 数据规模

- **景区文档**：约 800+ 篇结构化景区数据
- **问答文档**：约 9000+ 篇游客问答数据
- **总文档数**：约 10,000 篇
- **分类数**：6 类（景区、美食、住宿、交通、购物、攻略）
- **领域词汇**：2000+ 个西安旅游特有词汇
- **知识图谱**：数百个实体节点、数千条关系边

---

## 📄 许可证

西安旅游智能检索系统 © 2026 — 教学实践项目
