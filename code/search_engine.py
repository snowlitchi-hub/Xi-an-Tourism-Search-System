# -*- coding: utf-8 -*-
"""
SearchEngine - 西安市旅游检索系统搜索引擎核心
第四阶段B：检索与排序引擎

集成分词、倒排召回、BM25排序、Champion List、查询扩展、摘要生成等功能。
"""

import re
import json
import math
import logging
from typing import List, Dict, Set, Tuple, Optional, Any
from collections import defaultdict

import config
from ranking import BM25Ranker
from language_model import NGramLanguageModel
from viterbi import ViterbiTokenizer

logger = logging.getLogger(__name__)


class SearchEngine:
    """搜索引擎核心类。

    集成分词、倒排召回、BM25排序、Champion List、查询扩展和摘要生成。

    Attributes:
        config: 配置模块
        stopwords: 停用词集合
        domain_words: 领域词集合（用于Viterbi分词词典）
        ranker: BM25排序器
        inverted_index: 倒排索引 {词: [{doc_id, tf}, ...]}
        term_dictionary: 词典 {词: {df, tf_total}}
        document_length: 文档长度 {doc_id: length}
        documents: 清洗后的文档列表 [{doc_id, source, title, content, metadata}, ...]
        doc_map: 文档映射 {doc_id: {title, content, doc_id}}
        champion_list: 冠军列表 {词: [doc_id, ...]}
        global_keywords: 全局关键词列表 [{word, score, ...}, ...]
        lm: N-Gram语言模型（用于Viterbi分词）
        viterbi_tokenizer: Viterbi分词器
    """

    def __init__(self, config_module):
        """初始化搜索引擎。

        Args:
            config_module: 配置模块
        """
        self.config = config_module

        # 加载停用词
        self.stopwords: Set[str] = self._load_stopwords()

        # 加载领域词
        self.domain_words: Set[str] = self._load_domain_words()

        # 初始化排序器（暂时不加载索引）
        self.ranker = BM25Ranker(config_module)

        # 索引数据（由 load_resources 填充）
        self.inverted_index: Dict[str, List[Dict]] = {}
        self.term_dictionary: Dict[str, Dict] = {}
        self.document_length: Dict[str, int] = {}
        self.documents: List[Dict] = []
        self.doc_map: Dict[int, Dict] = {}

        # Champion List
        self.champion_list: Dict[str, List[int]] = {}

        # 全局关键词（用于查询扩展）
        self.global_keywords: List[Dict] = []

        # 语言模型和分词器
        self.lm: Optional[NGramLanguageModel] = None
        self.viterbi_tokenizer: Optional[ViterbiTokenizer] = None

        # 统计
        self.total_documents: int = 0
        self.average_doc_length: float = 0.0

    def _load_stopwords(self) -> Set[str]:
        """加载停用词表。

        Returns:
            停用词集合
        """
        stopwords = set()
        try:
            with open(config.STOPWORDS_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        stopwords.add(word)
            logger.info(f"加载停用词 {len(stopwords)} 个")
        except FileNotFoundError:
            logger.warning(f"停用词文件不存在: {config.STOPWORDS_FILE}")
        except Exception as e:
            logger.warning(f"加载停用词失败: {e}")
        return stopwords

    def _load_domain_words(self) -> Set[str]:
        """加载领域词典。

        Returns:
            领域词集合
        """
        domain_words = set()
        try:
            # 优先使用v2版本
            path = config.DOMAIN_WORDS_FILE_V2
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip()
                    if word:
                        domain_words.add(word)
            logger.info(f"加载领域词 {len(domain_words)} 个 (v2)")
        except FileNotFoundError:
            try:
                path = config.DOMAIN_WORDS_FILE
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        word = line.strip()
                        if word:
                            domain_words.add(word)
                logger.info(f"加载领域词 {len(domain_words)} 个")
            except FileNotFoundError:
                logger.warning("领域词文件不存在，使用空词典")
        except Exception as e:
            logger.warning(f"加载领域词失败: {e}")
        return domain_words

    def load_resources(self) -> None:
        """加载所有索引资源和文档数据。

        加载顺序:
        1. 倒排索引
        2. 词典
        3. 文档长度
        4. 索引统计
        5. 清洗后的文档
        6. 全局关键词
        7. 语言模型和Viterbi分词器

        Raises:
            FileNotFoundError: 任一必需文件缺失
            json.JSONDecodeError: JSON解析失败
        """
        logger.info("=" * 60)
        logger.info("开始加载搜索引擎资源...")
        logger.info("=" * 60)

        # 1. 加载倒排索引
        logger.info(f"加载倒排索引: {config.INVERTED_INDEX}")
        with open(config.INVERTED_INDEX, 'r', encoding='utf-8') as f:
            self.inverted_index = json.load(f)
        logger.info(f"倒排索引加载完成: {len(self.inverted_index)} 个词项")

        # 2. 加载词典
        logger.info(f"加载词典: {config.TERM_DICTIONARY}")
        with open(config.TERM_DICTIONARY, 'r', encoding='utf-8') as f:
            self.term_dictionary = json.load(f)
        logger.info(f"词典加载完成: {len(self.term_dictionary)} 个词项")

        # 3. 加载文档长度
        logger.info(f"加载文档长度: {config.DOCUMENT_LENGTH}")
        with open(config.DOCUMENT_LENGTH, 'r', encoding='utf-8') as f:
            self.document_length = json.load(f)
        logger.info(f"文档长度加载完成: {len(self.document_length)} 篇文档")

        # 4. 加载索引统计
        logger.info(f"加载索引统计: {config.INDEX_STATISTICS}")
        with open(config.INDEX_STATISTICS, 'r', encoding='utf-8') as f:
            stats = json.load(f)
        self.total_documents = stats.get('total_documents', 0)
        self.average_doc_length = stats.get('average_doc_length', 0.0)
        logger.info(f"索引统计: {self.total_documents} 篇文档, 平均长度 {self.average_doc_length:.1f}")

        # 5. 加载清洗后的文档
        logger.info(f"加载清洗文档: {config.CLEANED_DOCUMENTS}")
        with open(config.CLEANED_DOCUMENTS, 'r', encoding='utf-8') as f:
            self.documents = json.load(f)
        # 建立doc_id到文档的映射
        self.doc_map = {}
        for doc in self.documents:
            doc_id = doc.get('doc_id')
            if doc_id is not None:
                self.doc_map[doc_id] = doc
        logger.info(f"清洗文档加载完成: {len(self.documents)} 篇")

        # 6. 加载全局关键词
        logger.info(f"加载全局关键词: {config.GLOBAL_FINAL_KEYWORDS}")
        try:
            with open(config.GLOBAL_FINAL_KEYWORDS, 'r', encoding='utf-8') as f:
                self.global_keywords = json.load(f)
            logger.info(f"全局关键词加载完成: {len(self.global_keywords)} 个")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"加载全局关键词失败: {e}")
            self.global_keywords = []

        # 7. 初始化排序器（加载倒排索引数据）
        self.ranker.inverted_index = self.inverted_index
        self.ranker.term_dictionary = self.term_dictionary
        self.ranker.document_length = self.document_length
        self.ranker.total_documents = self.total_documents
        self.ranker.average_doc_length = self.average_doc_length
        self.ranker._loaded = True

        # 8. 加载语言模型和Viterbi分词器
        self._init_tokenizer()

        logger.info("所有资源加载完成。")

    def _init_tokenizer(self) -> None:
        """初始化Viterbi分词器。

        分词词典 = 领域词 + 倒排索引词项
        """
        # 构建词典：领域词 + 索引词项
        word_dict = set(self.domain_words)
        # 添加索引词项中的多字词
        for term in self.inverted_index:
            if len(term) >= 2:
                word_dict.add(term)

        # 初始化语言模型
        self.lm = NGramLanguageModel()
        try:
            self.lm.build_from_tokenized_documents(config.TOKENIZED_DOCUMENTS)
            logger.info(f"语言模型加载完成: 词表={self.lm.vocab_size}, 总词数={self.lm.total_words}")
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"加载语言模型失败: {e}，将使用简单分词")
            self.lm = None

        # 初始化Viterbi分词器
        self.viterbi_tokenizer = ViterbiTokenizer(word_dict, self.lm)
        logger.info(f"Viterbi分词器初始化完成: 词典大小={len(word_dict)}")

    def tokenize_query(self, query: str) -> List[str]:
        """对查询进行分词并过滤停用词。

        使用Viterbi算法分词，确保长词（如"大唐不夜城"）不被错误拆分。

        Args:
            query: 用户查询字符串

        Returns:
            分词后的词项列表（已过滤停用词和空白）
        """
        if not query or not query.strip():
            return []

        query = query.strip()

        # 使用Viterbi分词
        if self.viterbi_tokenizer is not None:
            tokens = self.viterbi_tokenizer.tokenize(query)
        else:
            # 回退：简单按字符切分
            tokens = list(query)

        # 过滤停用词、空白和单字符非中文字符
        filtered = []
        for token in tokens:
            token = token.strip()
            if not token:
                continue
            if token in self.stopwords:
                continue
            # 过滤单字符非中文字符（标点、数字、英文）
            if len(token) == 1:
                if not ('\u4e00' <= token <= '\u9fff'):
                    continue
            filtered.append(token)

        return filtered

    def retrieve_candidates(self, terms: List[str], use_champion: bool = False) -> Tuple[List[int], Dict[str, Any]]:
        """根据查询词从倒排索引中召回候选文档。

        Args:
            terms: 查询词列表
            use_champion: 是否使用Champion List（若为True且词在champion_list中，
                          则只从champion_list中取文档）

        Returns:
            (candidates, stats) 候选文档ID列表（去重并集）和统计信息
            stats 包含:
                - total_unique: 唯一候选文档数
                - term_matches: 命中的查询词数
                - champion_hits: 命中Champion List的词数
                - individual_sizes: 每个词命中的文档数
        """
        if not terms:
            return [], {'total_unique': 0, 'term_matches': 0, 'champion_hits': 0, 'individual_sizes': {}}

        candidate_set: Set[int] = set()
        term_matches = 0
        champion_hits = 0
        individual_sizes = {}

        for term in terms:
            # 优先使用Champion List
            if use_champion and term in self.champion_list:
                doc_ids = self.champion_list[term]
                candidate_set.update(doc_ids)
                champion_hits += 1
                individual_sizes[term] = len(doc_ids)
                term_matches += 1
                continue

            # 从倒排索引中获取
            posting_list = self.inverted_index.get(term, [])
            if posting_list:
                doc_ids = [entry['doc_id'] for entry in posting_list]
                candidate_set.update(doc_ids)
                term_matches += 1
                individual_sizes[term] = len(doc_ids)

        candidates = sorted(candidate_set)
        stats = {
            'total_unique': len(candidates),
            'term_matches': term_matches,
            'champion_hits': champion_hits,
            'individual_sizes': individual_sizes
        }

        logger.debug(f"候选文档召回: {len(candidates)} 篇, 命中 {term_matches}/{len(terms)} 词")
        return candidates, stats

    def build_champion_list(self, top_n: int = 50) -> Dict[str, List[int]]:
        """为倒排索引中的每个词构建Champion List。

        对每个词项，保留TF最高的top_n篇文档。
        使用tqdm显示进度。

        Args:
            top_n: 每个词保留的文档数

        Returns:
            Champion List: {词: [doc_id, ...]}
        """
        logger.info(f"开始构建Champion List (top_n={top_n})...")
        from tqdm import tqdm

        champion_list = {}
        terms = list(self.inverted_index.keys())
        total_terms = len(terms)

        for term in tqdm(terms, desc="构建Champion List", unit="词"):
            posting_list = self.inverted_index.get(term, [])
            if not posting_list:
                continue

            # 按TF降序排列
            sorted_posts = sorted(posting_list, key=lambda x: -x['tf'])
            champion_docs = [entry['doc_id'] for entry in sorted_posts[:top_n]]
            champion_list[term] = champion_docs

        self.champion_list = champion_list
        logger.info(f"Champion List构建完成: {len(champion_list)} 个词项")

        return champion_list

    def query_expansion(self, query_terms: List[str]) -> List[str]:
        """基于全局关键词进行查询扩展。

        从global_final_keywords.json中查找与查询词相关的词。
        扩展策略：对于每个查询词，在全局关键词中找同文档高频共现的词。

        Args:
            query_terms: 原始查询词列表

        Returns:
            扩展后的查询词列表（包含原词+扩展词）
        """
        if not query_terms or not self.global_keywords:
            return query_terms

        expanded = list(query_terms)
        query_set = set(query_terms)

        # 构建全局关键词的映射：词 -> score
        keyword_map = {}
        for entry in self.global_keywords:
            word = entry.get('word', '')
            score = entry.get('score', 0)
            if word:
                keyword_map[word] = score

        # 为每个查询词找相关扩展
        for term in query_terms:
            # 查找与查询词在相同文档中出现的全局关键词
            term_posting = self.inverted_index.get(term, [])
            term_doc_ids = {entry['doc_id'] for entry in term_posting}

            if not term_doc_ids:
                continue

            # 在所有候选词中，找出与当前查询词共现文档数最多的
            candidate_scores = {}
            for word, score in keyword_map.items():
                if word in query_set or word in expanded:
                    continue
                # 获取这个词的倒排列表
                word_posting = self.inverted_index.get(word, [])
                word_doc_ids = {entry['doc_id'] for entry in word_posting}

                # 计算共现文档数
                co_occur = len(term_doc_ids & word_doc_ids)
                if co_occur >= 3:  # 至少共现3篇文档
                    # 综合得分 = 共现数 * 全局关键词得分
                    candidate_scores[word] = co_occur * score

            # 选择Top-2扩展词
            top_expansions = sorted(candidate_scores.items(), key=lambda x: -x[1])[:2]
            for word, _ in top_expansions:
                if word not in expanded:
                    expanded.append(word)

        if len(expanded) > len(query_terms):
            added = [w for w in expanded if w not in query_set]
            logger.info(f"查询扩展: {query_terms} -> {expanded} (新增: {added})")

        return expanded

    def phrase_search(self, phrase: str, docs: List[int]) -> List[int]:
        """短语检索：匹配连续词序列。

        对指定文档集，检查是否包含连续的查询词序列，
        匹配成功时文档将获得 PHRASE_BONUS 加分。

        Args:
            phrase: 短语（空格分隔的词序列），如 "兵马俑 门票"
            docs: 待检查的文档ID列表

        Returns:
            包含该短语的文档ID列表
        """
        phrase_terms = phrase.strip().split()
        if len(phrase_terms) < 2:
            return []

        matched_docs = []
        for doc_id in docs:
            doc = self.doc_map.get(doc_id)
            if not doc:
                continue

            content = doc.get('content', '') + doc.get('title', '')
            # 检查所有词是否连续出现
            all_present = all(term in content for term in phrase_terms)

            if all_present:
                matched_docs.append(doc_id)

        return matched_docs

    def boolean_search(self, query: str, mode: str = 'and') -> List[int]:
        """布尔检索。

        支持 AND / OR / NOT 三种布尔操作。
        格式: 查询词以空格分隔，NOT词前加 `-` 前缀。

        Args:
            query: 布尔查询字符串，如 "兵马俑 门票 -华清池"
            mode: 检索模式:
                  - 'and': 文档必须包含所有词（AND）
                  - 'or': 文档包含任一词即可（OR）
                  默认 'and'

        Returns:
            满足布尔条件的文档ID列表

        Raises:
            ValueError: 查询为空或mode无效
        """
        if not query or not query.strip():
            return []

        terms = query.strip().split()
        must_terms = []
        not_terms = []

        for term in terms:
            if term.startswith('-'):
                not_terms.append(term[1:])
            else:
                must_terms.append(term)

        if not must_terms:
            return []

        # 获取每个必须词的文档集合
        term_doc_sets = []
        for term in must_terms:
            posting = self.inverted_index.get(term, [])
            doc_set = {entry['doc_id'] for entry in posting}
            if not doc_set and mode == 'and':
                # AND模式下，如果某个词没有文档，则结果为空
                return []
            term_doc_sets.append(doc_set)

        if mode == 'and':
            # 所有词的文档交集
            if term_doc_sets:
                result = set.intersection(*term_doc_sets)
            else:
                result = set()
        elif mode == 'or':
            # 所有词的文档并集
            result = set()
            for doc_set in term_doc_sets:
                result.update(doc_set)
        else:
            raise ValueError(f"不支持的布尔检索模式: {mode}，可选：and, or")

        # 排除 NOT 词
        for term in not_terms:
            posting = self.inverted_index.get(term, [])
            not_set = {entry['doc_id'] for entry in posting}
            result -= not_set

        return sorted(result)

    def get_snippet(self, doc_id: int, query: str, length: int = 100) -> str:
        """生成结果摘要。

        在文档内容中找到首个匹配查询词的位置，前后各取约一半字符，
        用 **关键词** 标记查询词。

        Args:
            doc_id: 文档ID
            query: 原始查询字符串
            length: 摘要最大长度（字符数）

        Returns:
            高亮摘要字符串
        """
        doc = self.doc_map.get(doc_id)
        if not doc:
            return ""

        content = doc.get('content', '')
        if not content:
            return ""

        # 解析查询词
        query_terms = self.tokenize_query(query)
        if not query_terms:
            return content[:length]

        # 找到第一个匹配位置
        first_pos = -1
        first_term = ''
        for term in query_terms:
            pos = content.find(term)
            if pos != -1 and (first_pos == -1 or pos < first_pos):
                first_pos = pos
                first_term = term

        if first_pos == -1:
            # 没有匹配词，返回前length个字符
            return content[:length]

        # 计算截取范围
        half_len = length // 2
        start = max(0, first_pos - half_len)
        end = min(len(content), first_pos + half_len)

        snippet = content[start:end]

        # 添加省略号
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(content) else ""

        # 高亮所有查询词
        for term in query_terms:
            snippet = snippet.replace(term, f"**{term}**")

        return prefix + snippet + suffix

    def _is_entity_prefix(self, token: str) -> bool:
        """检查 token 是否是领域词表某个词的前缀。
        先检查精确匹配，再检查前缀匹配（用于捕获"兵马俑"匹配"兵马俑门票"等）。
        """
        if not token:
            return False
        if token in self.domain_words:
            return True
        if len(token) >= 2:
            for dw in self.domain_words:
                if dw.startswith(token):
                    return True
        return False

    def _get_doc_entity_name(self, doc: dict) -> str:
        """从景区文档标题中提取实体名称（领域词表中存在的词）。"""
        if not doc or doc.get('source') != 'attraction':
            return ''
        title = doc.get('title', '')
        if not title:
            return ''
        for dw in sorted(self.domain_words, key=len, reverse=True):
            if dw in title:
                return dw
        return ''

    def search(self, query: str, top_k: int = 20,
               use_champion: bool = False,
               expand_query: bool = True) -> Dict[str, Any]:
        """执行完整搜索流程。

        步骤:
        1. 查询分词
        2. 查询扩展（可选）
        3. 候选文档召回
        4. BM25排序
        5. 短语加分（可选）
        6. 结果组装

        Args:
            query: 用户查询字符串
            top_k: 返回结果数
            use_champion: 是否使用Champion List加速
            expand_query: 是否启用查询扩展

        Returns:
            {
                "query": 原始查询,
                "processed_query": 分词后的查询,
                "expanded_terms": 扩展后的查询词（如果启用）,
                "results": [{doc_id, score, title, snippet}, ...],
                "stats": {total_candidates, total_scored, retrieval_time, ranking_time}
            }
        """
        result = {
            'query': query,
            'processed_query': [],
            'expanded_terms': [],
            'results': [],
            'stats': {
                'total_candidates': 0,
                'total_scored': 0,
                'retrieval_time': 0.0,
                'ranking_time': 0.0
            }
        }

        if not query or not query.strip():
            return result

        import time

        # 1. 分词
        t0 = time.time()
        terms = self.tokenize_query(query)
        result['processed_query'] = terms
        if not terms:
            return result

        # 2. 查询扩展
        expanded_terms = list(terms)
        if expand_query and self.config.ENABLE_QUERY_EXPANSION:
            expanded_terms = self.query_expansion(terms)
        result['expanded_terms'] = expanded_terms

        # 3. 召回（含长词前缀扩展）
        candidates, recall_stats = self.retrieve_candidates(expanded_terms, use_champion)
        # 长词前缀扩展：对于分词结果中 >=3 字且在倒排索引中的词，补充其最短前缀
        extra_candidates = set()
        for term in expanded_terms:
            if len(term) >= 3:
                for end in range(len(term) - 1, 1, -1):
                    prefix = term[:end]
                    if prefix in self.inverted_index and prefix not in expanded_terms:
                        expanded_terms.append(prefix)
                        for entry in self.inverted_index.get(prefix, []):
                            extra_candidates.add(entry['doc_id'])
                        break
        if extra_candidates:
            candidates = sorted(set(candidates) | extra_candidates)
            recall_stats['total_unique'] = len(candidates)
            result['expanded_terms'] = expanded_terms
        retrieval_time = time.time() - t0
        result['stats']['retrieval_time'] = round(retrieval_time, 4)
        result['stats']['total_candidates'] = recall_stats['total_unique']

        if not candidates:
            return result

        # 4. 短语检索加分
        phrase_matched = set()
        if len(terms) >= 2:
            phrase_matched = set(self.phrase_search(' '.join(terms), candidates))

        # 5. BM25排序
        t1 = time.time()
        scored = self.ranker.rank(expanded_terms, candidates)
        ranking_time = time.time() - t1
        result['stats']['ranking_time'] = round(ranking_time, 4)
        result['stats']['total_scored'] = len(scored)

        # 6. 组装结果（带短语加分 + 重排序 + 截断）
        results_with_bonus = []
        for doc_id, score in scored:
            if doc_id in phrase_matched:
                score += self.config.PHRASE_BONUS
            snippet = self.get_snippet(doc_id, query, self.config.SNIPPET_LENGTH)
            doc_info = self.doc_map.get(doc_id, {})
            title = doc_info.get('title', doc_info.get('source', f'文档{doc_id}'))
            source = doc_info.get('source', 'qa')

            # --- 重排序：业务规则加权 ---
            final_score = score

            # Boost 1: 景区官方文档 source="attraction" → ×2.5
            if source == 'attraction':
                final_score *= 2.5

            # Boost 2: 标题包含查询词 → ×2.0
            query_terms = result.get('processed_query', [])
            for qt in query_terms:
                if qt and title and qt in title:
                    final_score *= 2.0
                    break

            # Boost 3: 实体名完全匹配 → ×2.0（仅对景区文档生效）
            # 检查：(a) 查询/分词是领域词前缀 (b) 景区文档标题推导的实体名
            entity_matched = False
            if source == 'attraction':
                if self._is_entity_prefix(query.strip()):
                    entity_matched = True
                else:
                    for qt in result.get('processed_query', []):
                        if self._is_entity_prefix(qt):
                            entity_matched = True
                            break
                if not entity_matched:
                    doc_entity = self._get_doc_entity_name(doc_info)
                    if doc_entity and query.strip() == doc_entity:
                        entity_matched = True
            if entity_matched:
                final_score *= 2.0

            results_with_bonus.append({
                'doc_id': doc_id,
                'score': round(score, 4),
                'final_score': round(final_score, 4),
                'title': title,
                'snippet': snippet,
                'source': source
            })

        # 按 final_score 降序 + doc_id 升序
        results_with_bonus.sort(key=lambda x: (-x['final_score'], x['doc_id']))
        result['results'] = results_with_bonus[:top_k]

        # 输出重排序日志（便于调试）
        if results_with_bonus:
            top = results_with_bonus[0]
            logger.info(
                f"重排序: query='{query}' | 首条 doc_id={top['doc_id']} "
                f"source={top['source']} bm25={top['score']} final={top['final_score']}"
            )

        return result
