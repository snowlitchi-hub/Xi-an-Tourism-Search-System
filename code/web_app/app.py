# -*- coding: utf-8 -*-
"""
Flask Web主入口 - 西安旅游智能检索系统
第八阶段：融合型知识图谱
"""

import sys
import os
import time
import logging

# 将当前目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, render_template, request, jsonify

import config
from search_module import SearchModule
from knowledge_api import KnowledgeGraphAPI
from itinerary_planner import plan_itinerary as plan_itinerary_fn

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 创建Flask应用
app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

# 全局模块
search_module = None
knowledge_api = None


def get_search_module():
    """获取或初始化搜索模块（单例）"""
    global search_module
    if search_module is None:
        logger.info("正在初始化搜索模块...")
        search_module = SearchModule(config)
        logger.info(f"搜索模块初始化完成，耗时 {search_module.load_time:.2f} 秒")
    return search_module


def get_knowledge_api():
    """获取或初始化知识图谱API（单例）"""
    global knowledge_api
    if knowledge_api is None:
        logger.info("正在初始化知识图谱API...")
        try:
            knowledge_api = KnowledgeGraphAPI(config)
            logger.info(f"知识图谱API初始化完成，耗时 {knowledge_api.load_time:.3f} 秒")
        except Exception as e:
            logger.warning(f"知识图谱API初始化失败: {e}")
            knowledge_api = None
    return knowledge_api


@app.route('/')
def index():
    """首页"""
    try:
        sm = get_search_module()
        categories = sm.get_categories()
        global_keywords = sm.get_global_keywords(top_n=50)
        return render_template(
            'index.html',
            categories=categories,
            global_keywords=global_keywords,
            CATEGORY_CN=config.CATEGORY_CN
        )
    except Exception as e:
        logger.error(f"首页加载失败: {e}", exc_info=True)
        return render_template(
            'index.html',
            categories={},
            global_keywords=[],
            CATEGORY_CN=config.CATEGORY_CN,
            error=f"数据加载失败: {str(e)}"
        )


@app.route('/search', methods=['GET', 'POST'])
def search_page():
    """搜索页面"""
    try:
        sm = get_search_module()
        query = request.args.get('query', '').strip()
        category = request.args.get('category', None)
        cluster = request.args.get('cluster', None)
        page = int(request.args.get('page', 1))
        page_size = int(request.args.get('page_size', config.PAGE_SIZE))

        if not query and not category:
            return render_template(
                'results.html',
                query='',
                results=[],
                total=0,
                page=1,
                total_pages=0,
                categories=sm.get_categories(),
                category_counts={},
                cluster_labels=[],
                selected_category=category,
                selected_cluster=cluster,
                global_keywords=sm.get_global_keywords(top_n=50),
                CATEGORY_CN=config.CATEGORY_CN,
                search_time=0
            )

        result = sm.search(query, category=category, cluster=cluster,
                          page=page, page_size=page_size)

        return render_template(
            'results.html',
            query=result['query'],
            results=result['results'],
            total=result['total'],
            page=result['page'],
            total_pages=result['total_pages'],
            categories=sm.get_categories(),
            category_counts=result['category_counts'],
            cluster_labels=result['cluster_labels'],
            selected_category=category,
            selected_cluster=cluster,
            global_keywords=sm.get_global_keywords(top_n=50),
            CATEGORY_CN=config.CATEGORY_CN,
            search_time=result['time']
        )
    except Exception as e:
        logger.error(f"搜索失败: {e}", exc_info=True)
        return render_template(
            'results.html',
            query=request.args.get('query', ''),
            results=[],
            total=0,
            page=1,
            total_pages=0,
            categories={},
            category_counts={},
            cluster_labels=[],
            selected_category=None,
            selected_cluster=None,
            global_keywords=[],
            CATEGORY_CN=config.CATEGORY_CN,
            search_time=0,
            error=str(e)
        )


@app.route('/api/search', methods=['POST'])
def api_search():
    """搜索API (JSON)"""
    try:
        sm = get_search_module()
        data = request.get_json(silent=True) or {}
        query = data.get('query', '').strip()
        category = data.get('category', None)
        cluster = data.get('cluster', None)
        page = int(data.get('page', 1))
        page_size = int(data.get('page_size', config.PAGE_SIZE))

        if not query and not category:
            return jsonify({
                'query': '',
                'total': 0,
                'page': 1,
                'page_size': page_size,
                'total_pages': 0,
                'results': [],
                'cluster_labels': [],
                'category_counts': {},
                'time': 0
            })

        result = sm.search(query, category=category, cluster=cluster,
                          page=page, page_size=page_size)
        return jsonify(result)

    except Exception as e:
        logger.error(f"API搜索失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/categories')
def api_categories():
    """分类导航数据API"""
    try:
        sm = get_search_module()
        categories = sm.get_categories()
        return jsonify(categories)
    except Exception as e:
        logger.error(f"获取分类数据失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/keywords')
def api_keywords():
    """全局关键词API"""
    try:
        sm = get_search_module()
        top_n = int(request.args.get('top_n', 50))
        keywords = sm.get_global_keywords(top_n=top_n)
        return jsonify(keywords)
    except Exception as e:
        logger.error(f"获取关键词失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/autocomplete', methods=['POST'])
def api_autocomplete():
    """搜索下拉提示API"""
    try:
        sm = get_search_module()
        data = request.get_json(silent=True) or {}
        query = data.get('query', '').strip()
        category = data.get('category', None)
        max_results = int(data.get('max_results', 8))

        if not query:
            return jsonify({'query': '', 'suggestions': []})

        suggestions = sm.get_autocomplete(query, category=category, max_results=max_results)
        return jsonify({
            'query': query,
            'suggestions': suggestions
        })
    except Exception as e:
        logger.error(f"自动补全失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/document/<int:doc_id>')
def api_document(doc_id):
    """获取单篇文档详情"""
    try:
        sm = get_search_module()
        doc = sm.cleaned_documents.get(str(doc_id), {})
        if not doc:
            return jsonify({'error': '文档不存在'}), 404

        cat = sm.doc_categories.get(f"doc_{doc_id}", {})
        kw = sm.doc_keywords.get(str(doc_id), [])
        cluster_info = sm.doc_clusters.get(f"doc_{doc_id}", {})

        return jsonify({
            'doc_id': doc_id,
            'title': doc.get('title', ''),
            'content': doc.get('content', ''),
            'source': doc.get('source', ''),
            'keywords': [k.get('word', '') for k in kw[:10]],
            'category': cat.get('category', 'unknown'),
            'probability': cat.get('probability', 0),
            'cluster': cluster_info.get('cluster'),
            'metadata': doc.get('metadata', {})
        })
    except Exception as e:
        logger.error(f"获取文档详情失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


# ==================== 智能行程规划API ====================


@app.route('/api/itinerary_planner', methods=['POST'])
def api_itinerary_planner():
    """智能行程规划API

    接收用户的自然语言查询，返回结构化多日行程。
    POST JSON: {"query": "西安2天想去兵马俑和吃美食"}
    返回: 行程 JSON（含每日活动、坐标、时间轴）
    """
    try:
        sm = get_search_module()
        data = request.get_json(silent=True) or {}
        query = data.get('query', '').strip()

        if not query:
            return jsonify({
                'error': '请输入行程需求描述',
                'query': '',
                'days': 0,
                'theme': '',
                'itinerary': []
            })

        result = plan_itinerary_fn(query, sm)
        return jsonify(result)

    except Exception as e:
        logger.error(f"行程规划失败: {e}", exc_info=True)
        return jsonify({'error': f'行程规划失败: {str(e)}'}), 500


# ==================== 知识图谱API ====================


@app.route('/api/knowledge')
def api_knowledge_entity():
    """实体查询API: GET /api/knowledge?entity=兵马俑"""
    try:
        ka = get_knowledge_api()
        if ka is None:
            return jsonify({'error': '知识图谱未初始化'}), 503
        entity = request.args.get('entity', '')
        if not entity:
            # 返回图谱统计信息
            return jsonify(ka.get_statistics())
        result = ka.get_entity(entity)
        return jsonify(result)
    except Exception as e:
        logger.error(f"知识图谱查询失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge/subgraph')
def api_knowledge_subgraph():
    """子图查询API: GET /api/knowledge/subgraph?entity=兵马俑&depth=2"""
    try:
        ka = get_knowledge_api()
        if ka is None:
            return jsonify({'error': '知识图谱未初始化'}), 503
        entity = request.args.get('entity', '')
        depth = int(request.args.get('depth', 1))
        if not entity:
            return jsonify({'error': '缺少entity参数'}), 400
        result = ka.get_subgraph(entity, depth)
        return jsonify(result)
    except Exception as e:
        logger.error(f"知识图谱子图查询失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge/search')
def api_knowledge_search():
    """实体搜索API: GET /api/knowledge/search?q=兵马"""
    try:
        ka = get_knowledge_api()
        if ka is None:
            return jsonify({'error': '知识图谱未初始化'}), 503
        query = request.args.get('q', '')
        top_n = int(request.args.get('top_n', 10))
        if not query:
            return jsonify([])
        results = ka.search_entity(query, top_n)
        return jsonify(results)
    except Exception as e:
        logger.error(f"知识图谱搜索失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@app.route('/api/knowledge/statistics')
def api_knowledge_statistics():
    """图谱统计API"""
    try:
        ka = get_knowledge_api()
        if ka is None:
            return jsonify({'error': '知识图谱未初始化'}), 503
        return jsonify(ka.get_statistics())
    except Exception as e:
        logger.error(f"获取图谱统计失败: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    logger.info(f"启动Web服务: http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(
        debug=config.FLASK_DEBUG,
        host=config.FLASK_HOST,
        port=config.FLASK_PORT
    )
