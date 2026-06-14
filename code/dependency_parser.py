# -*- coding: utf-8 -*-
"""
依存句法解析器 - 西安旅游知识图谱

数据说明：
  QAlist_XC_WGG.csv 每两行为一组问答：
    奇数行（row_idx%2==0）：问题文本（短文本，适合模式匹配）
    偶数行（row_idx%2==1）：CoNLL 格式的依存句法标注（每列一个词语，共10个tab分隔字段）

处理策略：
  1. 从偶数行解析 CoNLL 依存句法，直接提取依存关系三元组
  2. 从奇数行提取领域实体并进行模式匹配（文本短，速度快）
"""

import csv
import json
import re
import logging
import os
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


class DependencyParser:
    """依存关系解析器（CoNLL 解析 + 模式匹配）

    从问答 CSV 数据中提取 (subject, predicate, object) 三元组。
    """

    # 核心依存关系类型（只保留这5类）
    CORE_DEP_RELATIONS = {
        '主谓关系': 'nsubj',
        '动宾关系': 'dobj',
        '定中关系': 'att',
        '并列关系': 'conj',
        '介宾关系': 'prep',
        '状中结构': 'advmod',  # 补充
    }

    # 关系映射（依存类型 → 知识图谱关系名）
    DEP_TO_KG_RELATION = {
        '主谓关系': '关联',
        '动宾关系': '包含',
        '定中关系': '属性',
        '并列关系': '相关',
        '介宾关系': '位于',
        '状中结构': '方式',
    }

    # 关系模式模板: (正则, 关系类型, subject_group, predicate_group, object_group)
    # 用于匹配问题短文本
    RELATION_PATTERNS = [
        (r'(?:怎么|如何|怎样)(?:去|到|前往)(.+?)(?:$|的|呢|？|\?)', '交通', None, '怎么去', 1),
        (r'在(.+?)(?:哪里|什么地方|哪儿)(?:$|呢|？|\?)', '位于', None, '位于', 1),
        (r'有(.+?)(?:吗|么|什么|哪些)(.+?)(?:$|？|\?)', '包含', None, '包含', 2),
        (r'(.+?)(?:怎么样|好不好|好玩吗|值得去吗)', '评价', 1, '评价', None),
        (r'(.+?)(?:门票|票价|多少钱)', '票务', 1, '票价', None),
        (r'(.+?)(?:好吃|味道|美食|吃什么)', '美食', 1, '美食', None),
        (r'(.+?)(?:和|与|跟|及)(.+?)(?:有|是|在)', '相关', 1, '相关', 2),
        (r'(?:去|到|前往)(.+?)(?:玩|旅游|参观|游玩)?(?:$|的|呢|？|\?)', '推荐', None, '推荐', 1),
        (r'(.+?)(?:开放时间|营业时间|几点开门|几点关门)', '开放时间', 1, '开放时间', None),
        (r'(.+?)(?:怎么坐车|坐什么车|公交|地铁|交通)', '交通', 1, '交通', None),
        (r'(.+?)(?:住宿|住哪里|住|酒店|民宿)', '住宿', 1, '住宿', None),
        (r'(?:推荐|介绍|说说)(.+?)(?:$|的|吧|呢|？|\?)', '推荐', 1, '推荐', None),
    ]

    def __init__(self, config_module):
        self.config = config_module
        self.domain_words = self._load_domain_words()
        self.word_trie = {}
        self._build_word_trie()
        self.qa_data = []           # QA原始数据（含问题和标注）
        self.extracted_triples = []  # 解析结果

    def _load_domain_words(self) -> set:
        """加载领域词表"""
        words = set()
        for path in [self.config.DOMAIN_WORDS_FILE_V2, self.config.DOMAIN_WORDS_FILE]:
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    for line in f:
                        w = line.strip()
                        if w:
                            words.add(w)
                logger.info(f"加载领域词: {path} -> {len(words)} 词")
                break
            except FileNotFoundError:
                continue
        return words

    def load_qa_data(self, csv_path: str = None) -> List[Dict]:
        """加载问答CSV数据

        奇数行 → 问题文本（用于实体提取和模式匹配）
        偶数行 → CoNLL 依存标注（用于提取依存三元组）

        Args:
            csv_path: QA CSV文件路径

        Returns:
            QA数据列表，每项含 question, conll_tokens, doc_id
        """
        if csv_path is None:
            csv_path = self.config.QA_CSV
        logger.info(f"加载问答数据: {csv_path}")

        qa_pairs = []
        try:
            with open(csv_path, 'r', encoding='utf-8-sig') as f:
                reader = csv.reader(f)
                rows = list(reader)

            # 两行一组处理
            for i in range(0, len(rows) - 1, 2):
                question_row = rows[i]
                conll_row = rows[i + 1]

                # 问题文本（第1列）
                question_text = ''
                if question_row:
                    question_text = question_row[0].strip()
                    question_text = self._clean_text(question_text)

                # CoNLL 解析
                conll_tokens = self._parse_conll_row(conll_row)

                doc_id = self.config.QA_ID_OFFSET + (i // 2)

                if question_text or conll_tokens:
                    qa_pairs.append({
                        'doc_id': doc_id,
                        'question': question_text,
                        'conll_tokens': conll_tokens,
                        'row_idx': i
                    })

            logger.info(f"加载完成: {len(qa_pairs)} 组问答")
            self.qa_data = qa_pairs
            return qa_pairs

        except FileNotFoundError:
            logger.error(f"问答文件不存在: {csv_path}")
            return []
        except Exception as e:
            logger.error(f"加载问答数据失败: {e}")
            return []

    def _parse_conll_row(self, row: List[str]) -> List[Dict]:
        """解析 CoNLL 格式行

        每个 CSV 单元格内有 \n 分隔的多行，每行为一个词语的 CoNLL 标注：
        [id, word, lemma, pos_coarse, pos_fine, _, head_idx, relation, _, _]

        Returns:
            [{id, word, pos, head, relation}, ...]
        """
        tokens = []
        for cell in row:
            if not cell or not cell.strip():
                continue
            # 每个单元格内有 \n 分隔的多行（每个词语一行）
            lines = cell.strip().split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                fields = line.split('\t')
                if len(fields) < 8:
                    continue
                try:
                    token = {
                        'id': int(fields[0].strip()),
                        'word': fields[1].strip().lstrip('\ufeff'),
                        'pos': fields[3].strip(),
                        'head': int(fields[6].strip()) if fields[6].strip() != '_' else 0,
                        'relation': fields[7].strip(),
                    }
                    tokens.append(token)
                except (ValueError, IndexError):
                    continue
        return tokens

    def _clean_text(self, text: str) -> str:
        """清洗文本"""
        text = re.sub(r'<[^>]+>', '', text)
        text = re.sub(r'https?://[^\s]+', '', text)
        text = re.sub(r'[◆◇△▲○●★☆■□【】\\]', '', text)
        text = re.sub(r'\s+', '', text)
        return text.strip()

    _END = object()  # Trie 结束标记（object 保证不与任何字符冲突）

    def _build_word_trie(self):
        """构建领域词前缀树（Trie）"""
        self.word_trie = {}
        for word in self.domain_words:
            if len(word) < 2:
                continue
            node = self.word_trie
            for ch in word:
                if ch not in node:
                    node[ch] = {}
                node = node[ch]
            node[self._END] = word

    def _extract_entities(self, text: str) -> List[Tuple[str, int, int]]:
        """从文本中提取领域实体（Trie前缀树，线性扫描）"""
        if not text or not self.word_trie:
            return []

        entities = []
        used_positions = set()
        n = len(text)

        i = 0
        while i < n:
            if i in used_positions:
                i += 1
                continue

            node = self.word_trie
            matched_word = None
            matched_end = None
            j = i

            while j < n and text[j] in node:
                node = node[text[j]]
                j += 1
                if self._END in node:
                    overlap = False
                    for p in range(i, j):
                        if p in used_positions:
                            overlap = True
                            break
                    if not overlap:
                        matched_word = node[self._END]
                        matched_end = j

            if matched_word:
                entities.append((matched_word, i, matched_end))
                for p in range(i, matched_end):
                    used_positions.add(p)
                i = matched_end
            else:
                i += 1

        return entities

    def _extract_conll_triples(self, tokens: List[Dict], doc_id: int) -> List[Dict]:
        """从CoNLL依存句法中提取三元组

        对每个有核心关系的词语：(dependent, relation, head)
        如果dependent或head是领域实体，则生成三元组

        Returns:
            [{subject, predicate, object, source_doc, relation_type}, ...]
        """
        triples = []

        if not tokens:
            return triples

        # 建立 token_id → token 映射
        token_map = {t['id']: t for t in tokens}
        # 提取所有词语文本
        all_words = [t['word'] for t in tokens]
        all_text = ''.join(all_words)  # 用于实体识别
        entities_in_text = self._extract_entities(all_text)
        entity_words = {e[0] for e in entities_in_text}

        for token in tokens:
            rel = token['relation']
            # 只保留核心依存关系
            mapped = self.CORE_DEP_RELATIONS.get(rel)
            if mapped is None:
                continue

            head_id = token['head']
            if head_id == 0 or head_id not in token_map:
                continue

            head_token = token_map[head_id]
            dep_word = token['word']
            head_word = head_token['word']

            # 跳过标点
            if token['pos'] in ('wp', 'w') or head_token['pos'] in ('wp', 'w'):
                continue

            # 至少一个词是领域实体
            dep_is_entity = dep_word in entity_words
            head_is_entity = head_word in entity_words
            if not dep_is_entity and not head_is_entity:
                continue

            # 映射为知识图谱关系名
            kg_rel = self.DEP_TO_KG_RELATION.get(rel, '相关')

            # 根据关系类型决定 subject/object 的顺序
            if mapped == 'nsubj':
                # 主语-谓语：subject=实体(主语), object=动词(谓语)
                subj = dep_word if dep_is_entity else head_word
                obj = head_word if dep_is_entity else dep_word
            elif mapped == 'dobj':
                # 动宾：subject=动词, object=实体(宾语)
                subj = head_word if head_is_entity else dep_word
                obj = dep_word if dep_is_entity else head_word
            elif mapped == 'att':
                # 定中：subject=修饰语, object=中心语
                subj = dep_word if dep_is_entity else head_word
                obj = head_word if dep_is_entity else dep_word
            elif mapped == 'conj':
                # 并列：两个实体并列
                subj = dep_word
                obj = head_word
            elif mapped == 'prep':
                # 介宾：subject=介词相关实体, object=宾语实体
                subj = head_word if head_is_entity else dep_word
                obj = dep_word if dep_is_entity else head_word
            else:
                subj = dep_word
                obj = head_word

            triples.append({
                'subject': subj,
                'predicate': kg_rel,
                'object': obj,
                'relation_type': f'dep_{mapped}',
                'source_doc': doc_id,
                'source': 'QA_dependency',
            })

        return triples

    def parse_sentence(self, text: str, doc_id: int = None) -> List[Dict]:
        """解析单条问题文本，提取模式匹配三元组

        用于短文本（问题行），速度快

        Returns:
            [{subject, predicate, object, source_doc, relation_type}, ...]
        """
        triples = []
        if not text or len(text) < 5:
            return triples

        # 1. 提取实体
        entities = self._extract_entities(text)

        # 2. 模式匹配
        for pattern, rel_type, subj_grp, pred_grp, obj_grp in self.RELATION_PATTERNS:
            match = re.search(pattern, text)
            if not match:
                continue

            subject = None
            obj = None
            predicate = pred_grp if pred_grp else rel_type

            if subj_grp is not None:
                subject = match.group(subj_grp).strip()
                # 从实体中精确匹配subject
                if entities and subject:
                    for entity, _, _ in entities:
                        if entity in subject or subject in entity:
                            subject = entity
                            break
            else:
                # 从上下文中找最近实体作为subject
                if entities:
                    subject = entities[0][0]

            if obj_grp is not None:
                obj = match.group(obj_grp).strip()
                if entities and obj:
                    for entity, _, _ in entities:
                        if entity in obj or obj in entity:
                            obj = entity
                            break

            if subject or obj:
                triples.append({
                    'subject': subject or '',
                    'predicate': predicate,
                    'object': obj or '',
                    'relation_type': rel_type,
                    'source_doc': doc_id,
                    'source': 'QA_pattern',
                })

        # 3. 实体共现关系（距离约束）
        if len(entities) >= 2:
            for i in range(len(entities)):
                for j in range(i + 1, len(entities)):
                    distance = entities[j][1] - entities[i][2]
                    if 0 < distance < 30:
                        triples.append({
                            'subject': entities[i][0],
                            'predicate': '相关',
                            'object': entities[j][0],
                            'relation_type': 'co_occur',
                            'source_doc': doc_id,
                            'source': 'QA_co_occur',
                        })

        return triples

    def parse_all(self) -> List[Dict]:
        """解析所有问答数据

        1. 从CoNLL依存标注提取依存关系三元组
        2. 从问题文本提取模式匹配三元组

        Returns:
            所有提取的三元组列表
        """
        logger.info("开始解析依存关系...")
        all_triples = []
        total = len(self.qa_data)

        for idx, item in enumerate(self.qa_data):
            doc_id = item['doc_id']

            # 1. 从 CoNLL 依存标注提取
            conll_triples = self._extract_conll_triples(item['conll_tokens'], doc_id)
            all_triples.extend(conll_triples)

            # 2. 从问题短文本提取（模式匹配+共现）
            if item['question']:
                q_triples = self.parse_sentence(item['question'], doc_id)
                all_triples.extend(q_triples)

            if (idx + 1) % 500 == 0:
                logger.info(f"  解析进度: {idx+1}/{total}, 已提取 {len(all_triples)} 个三元组")

        logger.info(f"解析完成: 共提取 {len(all_triples)} 个三元组")

        # 去重
        seen = set()
        unique_triples = []
        for t in all_triples:
            key = (t['subject'], t['predicate'], t['object'], t['source_doc'])
            if key not in seen:
                seen.add(key)
                unique_triples.append(t)

        logger.info(f"去重后: {len(unique_triples)} 个三元组")
        self.extracted_triples = unique_triples
        return unique_triples

    def filter_low_frequency(self, min_support: int = 2) -> List[Dict]:
        """过滤低频三元组"""
        triple_docs = defaultdict(set)
        for t in self.extracted_triples:
            key = (t['subject'], t['predicate'], t['object'])
            if t['source_doc']:
                triple_docs[key].add(t['source_doc'])

        filtered = []
        for t in self.extracted_triples:
            key = (t['subject'], t['predicate'], t['object'])
            if len(triple_docs[key]) >= min_support:
                filtered.append(t)

        removed = len(self.extracted_triples) - len(filtered)
        logger.info(f"低频过滤: 移除 {removed} 个, 保留 {len(filtered)} 个 (min_support={min_support})")
        self.extracted_triples = filtered
        return filtered

    def save_json(self, output_path: str):
        """保存解析结果为JSON"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.extracted_triples, f, ensure_ascii=False, indent=2)
        logger.info(f"保存依存解析结果: {output_path} ({len(self.extracted_triples)} 条)")


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
    import config
    parser = DependencyParser(config)
    parser.load_qa_data()
    parser.parse_all()
    parser.filter_low_frequency(min_support=2)
    parser.save_json(config.KG_DEPENDENCY_CLEAN)
    print("依存解析完成。")
