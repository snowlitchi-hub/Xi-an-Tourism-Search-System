/**
 * main.js - 西安旅游智能检索系统前端交互
 * 数字敦煌风格 · 暗色主题
 */

// ==================== 全局状态 ====================

var currentQuery = '';
var currentCategory = '';
var currentCluster = null;
var currentPage = 1;

var CATEGORY_KEYS = ['attraction', 'food', 'hotel', 'transport', 'shopping', 'guide'];

var CATEGORY_COLORS = {
    'attraction': '#5B8C5A',
    'food': '#C97D4A',
    'hotel': '#5A7D9A',
    'transport': '#7A6A9A',
    'shopping': '#B8727A',
    'guide': '#C9A84C'
};

// ==================== 导航系统（页面栈 + 面包屑 + 返回/首页） ====================

/**
 * pageStack 数据结构:
 * [
 *   {
 *     query: string,       // 搜索词
 *     category: string,    // 分类key (如 "attraction")
 *     cluster: number|null,// 聚类ID
 *     clusterLabel: string,// 聚类名称
 *     label: string,       // 显示标签（如 "搜索：兵马俑"）
 *     url: string          // 对应URL
 *   },
 *   ...
 * ]
 * 存储在 sessionStorage 中，刷新后不丢失
 */

/**
 * 从 sessionStorage 获取页面栈
 */
function getPageStack() {
    try {
        return JSON.parse(sessionStorage.getItem('pageStack')) || [];
    } catch (e) {
        return [];
    }
}

/**
 * 保存页面栈到 sessionStorage
 */
function savePageStack(stack) {
    try {
        sessionStorage.setItem('pageStack', JSON.stringify(stack));
    } catch (e) {
        // sessionStorage 满时静默失败
    }
}

/**
 * 获取分类的中文名称
 */
function getCategoryName(catKey) {
    var names = {
        'attraction': '景区', 'food': '美食', 'hotel': '住宿',
        'transport': '交通', 'shopping': '购物', 'guide': '攻略'
    };
    return names[catKey] || catKey;
}

/**
 * 构建当前页的面包屑条目数组
 * 返回: [{label, url}, ...]
 */
function buildBreadcrumbItems(state) {
    var items = [];
    var baseUrl = '/search';

    // 根：首页
    items.push({ label: '首页', url: '/' });

    // 第一级：搜索词
    if (state.query) {
        var params = '?query=' + encodeURIComponent(state.query);
        items.push({
            label: '搜索：' + state.query,
            url: baseUrl + params
        });
    }

    // 第二级：分类
    if (state.category) {
        var params2 = '?query=' + encodeURIComponent(state.query || '') +
                      '&category=' + encodeURIComponent(state.category);
        items.push({
            label: '分类：' + getCategoryName(state.category),
            url: baseUrl + params2
        });
    }

    // 第三级：聚类
    if (state.cluster !== null && state.cluster !== undefined && state.cluster !== '') {
        var clusterLabel = state.clusterLabel || ('聚类#' + state.cluster);
        var params3 = '?query=' + encodeURIComponent(state.query || '') +
                      '&category=' + encodeURIComponent(state.category || '') +
                      '&cluster=' + state.cluster;
        items.push({
            label: '聚类：' + clusterLabel,
            url: baseUrl + params3
        });
    }

    return items;
}

/**
 * 初始化导航系统（在页面加载时调用）
 */
function initNavSystem() {
    var navBar = document.getElementById('nav-bar');
    var breadcrumb = document.getElementById('breadcrumb');
    var backBtn = document.getElementById('backBtn');
    if (!navBar || !breadcrumb) return;

    // 获取当前页状态
    var state = window._pageState || {
        query: typeof query !== 'undefined' ? query : '',
        category: typeof selectedCategory !== 'undefined' ? selectedCategory : '',
        cluster: typeof selectedCluster !== 'undefined' ? selectedCluster : null,
        clusterLabel: '',
        page: 1
    };

    // 1. 将当前页压入 pageStack
    var stack = getPageStack();

    // 生成当前页的标签和URL
    var currentLabel = '首页';
    if (state.cluster !== null && state.cluster !== '') {
        currentLabel = state.clusterLabel || ('聚类#' + state.cluster);
    } else if (state.category) {
        currentLabel = getCategoryName(state.category);
    } else if (state.query) {
        currentLabel = state.query;
    }

    var currentUrl = window.location.pathname + window.location.search;

    // 避免重复推入相同页面
    var lastItem = stack.length > 0 ? stack[stack.length - 1] : null;
    if (!lastItem || lastItem.url !== currentUrl) {
        stack.push({
            query: state.query || '',
            category: state.category || '',
            cluster: state.cluster !== null && state.cluster !== undefined ? state.cluster : null,
            clusterLabel: state.clusterLabel || '',
            label: currentLabel,
            url: currentUrl
        });
        savePageStack(stack);
    }

    // 2. 渲染面包屑
    renderBreadcrumb();

    // 3. 显示/隐藏导航栏
    if (stack.length > 1) {
        navBar.style.display = 'flex';
    } else {
        navBar.style.display = 'none';
    }
}

/**
 * 渲染面包屑导航
 */
function renderBreadcrumb() {
    var el = document.getElementById('breadcrumb');
    var navBar = document.getElementById('nav-bar');
    if (!el) return;

    var stack = getPageStack();

    // 只有首页时隐藏导航栏
    if (stack.length <= 1) {
        navBar.style.display = 'none';
        return;
    }
    navBar.style.display = 'flex';

    // 构建面包屑条目（基于当前URL参数，更准确）
    var state = window._pageState || {};
    var items = buildBreadcrumbItems(state);

    var html = '';
    for (var i = 0; i < items.length; i++) {
        var item = items[i];
        var isLast = (i === items.length - 1);
        if (i > 0) {
            html += '<span class="breadcrumb-sep">›</span>';
        }
        if (isLast) {
            html += '<span class="breadcrumb-item breadcrumb-current">' + escapeHtml(item.label) + '</span>';
        } else {
            html += '<span class="breadcrumb-item breadcrumb-link" onclick="navigateToUrl(\'' + item.url.replace(/'/g, "\\'") + '\')">' + escapeHtml(item.label) + '</span>';
        }
    }
    el.innerHTML = html;
}

/**
 * 返回上一页
 */
function goBack() {
    var stack = getPageStack();
    if (stack.length <= 1) {
        goHome();
        return;
    }

    // 弹出当前页
    stack.pop();
    var prev = stack[stack.length - 1];
    savePageStack(stack);

    // 导航到上一页
    window.location.href = prev.url;
}

/**
 * 返回首页
 */
function goHome() {
    // 清空页面栈
    sessionStorage.removeItem('pageStack');
    window.location.href = '/';
}

/**
 * 点击面包屑跳转到指定层级
 */
function navigateToUrl(url) {
    if (!url || url === '/') {
        goHome();
        return;
    }
    // 截断 pageStack 到该条目所在位置
    var stack = getPageStack();
    var targetIndex = -1;
    for (var i = 0; i < stack.length; i++) {
        if (stack[i].url === url) {
            targetIndex = i;
            break;
        }
    }
    if (targetIndex >= 0) {
        stack = stack.slice(0, targetIndex + 1);
        savePageStack(stack);
    }
    window.location.href = url;
}

// ==================== 分类导航渲染（首页用） ====================

function renderCategories() {
    var list = document.getElementById('category-list');
    if (!list || typeof categories === 'undefined') return;
    var html = '';
    CATEGORY_KEYS.forEach(function(key) {
        var cat = categories[key];
        if (!cat) return;
        html += '<div class="category-card category-' + key + '" onclick="window.location.href=\'/search?category=' + key + '&query=\'">' +
            '<div class="category-card-header">' +
            '<span class="category-name">' + cat.name_cn + '</span>' +
            '<span class="category-count">' + cat.count + '篇</span>' +
            '</div>' +
            '<div class="category-keywords">' +
            (cat.keywords_top5 || []).map(function(kw) {
                return '<span class="keyword-tag" onclick="event.stopPropagation();window.location.href=\'/search?query=' + encodeURIComponent(kw) + '\'">' + kw + '</span>';
            }).join('') +
            '</div></div>';
    });
    list.innerHTML = html;
}

// ==================== 快速搜索标签渲染（首页用） ====================

function renderQuickTags() {
    var el = document.getElementById('quick-tags');
    if (!el) return;
    var tags = ['兵马俑','大雁塔','回民街','西安城墙','华清宫','钟楼','门票价格','交通路线','住宿推荐','西安美食'];
    el.innerHTML = tags.map(function(t) {
        return '<a href="/search?query=' + encodeURIComponent(t) + '" class="quick-tag">' + t + '</a>';
    }).join('');
}

// ==================== 搜索下拉提示 (Autocomplete) ====================

function setupSearchSuggestions() {
    var input = document.querySelector('.search-input');
    var suggestions = document.getElementById('suggestions');

    // 如果 suggestions 容器不存在，动态创建
    if (!suggestions) {
        suggestions = document.createElement('div');
        suggestions.id = 'suggestions';
        var searchBox = document.querySelector('.search-box');
        if (searchBox) {
            searchBox.appendChild(suggestions);
        }
    }

    if (!input || !suggestions) return;

    var debounceTimer;
    var selectedIndex = -1;
    var currentData = [];

    input.addEventListener('input', function() {
        clearTimeout(debounceTimer);
        var val = this.value.trim();
        suggestions.style.display = 'none';
        suggestions.innerHTML = '';
        selectedIndex = -1;
        currentData = [];

        if (val.length === 0) return;

        debounceTimer = setTimeout(function() {
            fetch('/api/autocomplete', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({query: val, max_results: 10})
            })
            .then(function(resp) { return resp.json(); })
            .then(function(data) {
                var items = data.suggestions || [];
                if (items.length === 0) {
                    suggestions.style.display = 'none';
                    return;
                }
                currentData = items;
                var html = '';
                for (var i = 0; i < items.length; i++) {
                    var item = items[i];
                    var typeLabel = '';
                    if (item.type === 'attraction') typeLabel = '景区';
                    else if (item.type === 'domain') typeLabel = '景点';
                    else if (item.type === 'qa') typeLabel = '问答';
                    html += '<div class="suggestion-item" data-index="' + i + '">';
                    html += '<span class="suggestion-title">' + escapeHtml(item.text) + '</span>';
                    html += '<span class="suggestion-cat">' + typeLabel + '</span>';
                    html += '</div>';
                }
                suggestions.innerHTML = html;
                suggestions.style.display = 'block';

                // 点击联想项填充搜索框并跳转
                var items = suggestions.querySelectorAll('.suggestion-item');
                for (var j = 0; j < items.length; j++) {
                    (function(idx) {
                        items[idx].addEventListener('click', function() {
                            var text = currentData[idx].text;
                            input.value = text;
                            suggestions.style.display = 'none';
                            window.location.href = '/search?query=' + encodeURIComponent(text);
                        });
                    })(j);
                }
            })
            .catch(function() {
                suggestions.style.display = 'none';
            });
        }, 200);
    });

    // 键盘导航
    input.addEventListener('keydown', function(e) {
        var items = suggestions.querySelectorAll('.suggestion-item');
        if (items.length === 0) return;

        if (e.key === 'ArrowDown') {
            e.preventDefault();
            selectedIndex = Math.min(selectedIndex + 1, items.length - 1);
            updateSelected(items);
        } else if (e.key === 'ArrowUp') {
            e.preventDefault();
            selectedIndex = Math.max(selectedIndex - 1, -1);
            updateSelected(items);
        } else if (e.key === 'Enter' && selectedIndex >= 0) {
            e.preventDefault();
            var text = currentData[selectedIndex].text;
            input.value = text;
            suggestions.style.display = 'none';
            window.location.href = '/search?query=' + encodeURIComponent(text);
        }
    });

    function updateSelected(items) {
        for (var i = 0; i < items.length; i++) {
            if (i === selectedIndex) {
                items[i].classList.add('suggestion-active');
            } else {
                items[i].classList.remove('suggestion-active');
            }
        }
    }

    document.addEventListener('click', function(e) {
        if (!suggestions.contains(e.target) && !input.contains(e.target)) {
            suggestions.style.display = 'none';
        }
    });

    input.addEventListener('keydown', function(e) {
        if (e.key === 'Escape') {
            suggestions.style.display = 'none';
        }
    });
}

// ==================== HTML转义 ====================

function escapeHtml(text) {
    if (!text) return '';
    var div = document.createElement('div');
    div.appendChild(document.createTextNode(text));
    return div.innerHTML;
}

// ==================== ECharts 词云 ====================

/**
 * 渲染词云图表
 * @param {string} elementId DOM元素ID
 * @param {Array} data 词云数据 [{word, score}, ...]
 * @param {number} width 宽度
 * @param {number} height 高度
 */
function renderWordCloud(elementId, data, width, height) {
    var el = document.getElementById(elementId);
    if (!el || !data || data.length === 0) return;

    var chart = echarts.getInstanceByDom(el);
    if (chart) {
        chart.dispose();
    }

    chart = echarts.init(el);

    var colors = [
        '#C9A84C', '#D4A843', '#5B8C5A', '#C97D4A',
        '#5A7D9A', '#7A6A9A', '#B8727A', '#B8860B',
        '#E8C85A', '#8B8682', '#A0522D', '#6B8E6A'
    ];

    var option = {
        tooltip: {
            trigger: 'item',
            formatter: function(params) {
                return params.name + ': ' + params.value.toFixed(2);
            }
        },
        series: [{
            type: 'wordCloud',
            shape: 'circle',
            left: 'center',
            top: 'center',
            width: '90%',
            height: '90%',
            sizeRange: [12, 40],
            rotationRange: [-30, 30],
            rotationStep: 15,
            gridSize: 8,
            drawOutOfBound: false,
            layoutAnimation: true,
            textStyle: {
                fontFamily: 'sans-serif',
                fontWeight: 'bold',
                color: function() {
                    return colors[Math.floor(Math.random() * colors.length)];
                }
            },
            emphasis: {
                textStyle: {
                    color: '#D4A843',
                    fontSize: function(params) {
                        return Math.min(params.value, 45);
                    }
                }
            },
            data: data.map(function(item) {
                return {
                    name: item.word,
                    value: item.score || item.final_score || 5
                };
            })
        }]
    };

    chart.setOption(option);
    chart.resize();

    window.addEventListener('resize', function() {
        chart.resize();
    });
}

// ==================== ECharts 聚类柱状图 ====================

/**
 * 渲染聚类柱状图
 * @param {string} elementId DOM元素ID
 * @param {Array} data 聚类数据 [{label, count, ...}, ...]
 */
function renderClusterChart(elementId, data) {
    var el = document.getElementById(elementId);
    if (!el || !data || data.length === 0) return;

    var chart = echarts.getInstanceByDom(el);
    if (chart) {
        chart.dispose();
    }

    chart = echarts.init(el);

    var colors = ['#5B8C5A', '#C97D4A', '#5A7D9A', '#7A6A9A', '#B8727A', '#C9A84C'];
    var names = data.map(function(item) {
        var label = item.label || ('簇' + item.cluster_id);
        return label.length > 12 ? label.substring(0, 12) + '...' : label;
    });
    var counts = data.map(function(item) { return item.count; });

    var option = {
        tooltip: {
            trigger: 'axis',
            axisPointer: { type: 'shadow' },
            formatter: function(params) {
                var p = params[0];
                var item = data[p.dataIndex];
                var label = item.label || ('簇' + item.cluster_id);
                return '<strong>' + label + '</strong><br/>' +
                       '文档数: ' + item.count + '<br/>' +
                       '聚类ID: ' + item.cluster_id;
            }
        },
        grid: {
            left: '3%',
            right: '4%',
            bottom: '15%',
            top: '5%',
            containLabel: true
        },
        xAxis: {
            type: 'category',
            data: names,
            axisLabel: {
                rotate: 30,
                fontSize: 11,
                interval: 0
            }
        },
        yAxis: {
            type: 'value',
            name: '文档数',
            minInterval: 1
        },
        series: [{
            type: 'bar',
            data: data.map(function(item, index) {
                return {
                    value: item.count,
                    itemStyle: {
                        color: colors[index % colors.length],
                        borderRadius: [4, 4, 0, 0]
                    }
                };
            }),
            barWidth: '50%',
            emphasis: {
                itemStyle: {
                    shadowBlur: 10,
                    shadowColor: 'rgba(0,0,0,0.2)'
                }
            }
        }]
    };

    // 点击事件 - 聚类过滤
    chart.on('click', function(params) {
        var index = params.dataIndex;
        var item = data[index];
        if (item && item.cluster_id !== undefined) {
            var url = new URL(window.location.href);
            url.searchParams.set('cluster', item.cluster_id);
            url.searchParams.set('page', '1');
            window.location.href = url.toString();
        }
    });

    chart.setOption(option);

    window.addEventListener('resize', function() {
        chart.resize();
    });
}

// ==================== 文档详情弹窗 ====================

/**
 * 显示文档详情弹窗
 * @param {number} docId 文档ID
 */
function showDocument(docId) {
    var modal = document.getElementById('doc-modal');
    var title = document.getElementById('modal-title');
    var content = document.getElementById('modal-content');

    title.textContent = '加载中...';
    content.textContent = '正在获取文档详情...';
    modal.style.display = 'flex';

    fetch('/api/document/' + docId)
        .then(function(response) {
            return response.json();
        })
        .then(function(data) {
            if (data.error) {
                title.textContent = '加载失败';
                content.textContent = data.error;
                return;
            }
            title.textContent = data.title || '文档 #' + data.doc_id;
            var html = '';
            html += '<div class="doc-full-content">' + escapeHtml(data.content || '暂无内容') + '</div>';
            if (data.metadata && Object.keys(data.metadata).length > 0) {
                html += '<div class="doc-metadata" style="margin-top:15px;border-top:1px solid rgba(201,168,76,0.2);padding-top:15px;">';
                html += '<h4 style="color:#DDC9AD;margin-bottom:8px;font-family:var(--font-display);">详细信息</h4>';
                html += '<table style="width:100%;border-collapse:collapse;">';
                for (var key in data.metadata) {
                    if (data.metadata[key]) {
                        html += '<tr>';
                        html += '<td style="padding:4px 8px;color:#8B8682;font-weight:bold;width:80px;">' + key + '</td>';
                        html += '<td style="padding:4px 8px;color:#DDC9AD;">' + escapeHtml(data.metadata[key]) + '</td>';
                        html += '</tr>';
                    }
                }
                html += '</table>';
                html += '</div>';
            }
            if (data.keywords && data.keywords.length > 0) {
                html += '<div style="margin-top:12px;">';
                html += '<strong style="color:#8B8682;">关键词: </strong>';
                data.keywords.forEach(function(kw) {
                    html += '<span style="display:inline-block;padding:2px 10px;background:rgba(201,168,76,0.12);border-radius:10px;font-size:0.8em;margin:2px;color:#D4A843;">' + kw + '</span>';
                });
                html += '</div>';
            }
            content.innerHTML = html;
        })
        .catch(function(err) {
            title.textContent = '加载失败';
            content.textContent = '获取文档详情时出错: ' + err.message;
        });
}

/**
 * 关闭弹窗
 */
function closeModal() {
    var modal = document.getElementById('doc-modal');
    if (modal) {
        modal.style.display = 'none';
    }
}

// ==================== 知识图谱可视化（增强版） ====================

/**
 * 知识图谱颜色映射（按实体类型）
 */
var KG_TYPE_COLORS = {
    'attraction': '#5B8C5A',
    'food': '#C97D4A',
    'hotel': '#5A7D9A',
    'transport': '#7A6A9A',
    'shopping': '#B8727A',
    'guide': '#C9A84C',
    'unknown': '#8B8682'
};

/**
 * 知识图谱关系颜色映射
 */
var KG_RELATION_COLORS = {
    '邻近': '#5B8C5A',
    '同类': '#5A7D9A',
    '共现': '#7A6A9A',
    '特征': '#C97D4A',
    '推荐': '#B8727A',
    '相关': '#C9A84C'
};

/**
 * 显示知识图谱弹窗
 * @param {string} entityName 实体名称
 */
function showKnowledgeGraph(entityName) {
    var modal = document.getElementById('kg-modal');
    var title = document.getElementById('kg-title');
    var chartDiv = document.getElementById('kg-chart');

    title.textContent = '知识图谱: ' + entityName;
    chartDiv.innerHTML = '<div class="kg-loading">加载知识图谱...</div>';
    modal.style.display = 'flex';

    fetch('/api/knowledge/subgraph?entity=' + encodeURIComponent(entityName) + '&depth=1')
        .then(function(response) { return response.json(); })
        .then(function(data) {
            if (data.error) {
                chartDiv.innerHTML = '<div class="kg-loading">' + data.error + '</div>';
                return;
            }
            if (!data.nodes || data.nodes.length === 0) {
                chartDiv.innerHTML = '<div class="kg-loading">该实体暂无关联节点</div>';
                return;
            }
            renderKnowledgeGraph(chartDiv, data, entityName);
        })
        .catch(function(err) {
            chartDiv.innerHTML = '<div class="kg-loading">加载失败: ' + err.message + '</div>';
        });
}

/**
 * 关闭知识图谱弹窗
 */
function closeKGModal() {
    var modal = document.getElementById('kg-modal');
    if (modal) {
        modal.style.display = 'none';
    }
    var chartDiv = document.getElementById('kg-chart');
    var chart = echarts.getInstanceByDom(chartDiv);
    if (chart) {
        chart.dispose();
    }
}

/**
 * 渲染知识图谱 ECharts 关系图
 * @param {HTMLElement} dom DOM元素
 * @param {Object} data 子图数据 {nodes, edges, center}
 * @param {string} center 中心实体名称
 */
function renderKnowledgeGraph(dom, data, center) {
    var chart = echarts.getInstanceByDom(dom);
    if (chart) {
        chart.dispose();
    }

    chart = echarts.init(dom);

    // 转换节点数据
    var nodes = data.nodes.map(function(node) {
        var nodeType = node.type || 'unknown';
        var size = node.doc_count ? Math.min(30 + node.doc_count, 80) : 25;
        if (node.id === center) {
            size = Math.max(size, 50);
        }
        // 根据分类获取颜色，中心节点使用金色强调
        var nodeColor = KG_TYPE_COLORS[nodeType] || '#8B8682';
        if (node.id === center) {
            nodeColor = '#C9A84C';
        }
        return {
            id: node.id,
            name: node.name || node.id,
            value: node.doc_count || 0,
            symbolSize: size,
            itemStyle: {
                color: nodeColor,
                borderColor: node.id === center ? '#D4A843' : 'rgba(255,255,255,0.3)',
                borderWidth: node.id === center ? 3 : 1,
                shadowBlur: node.id === center ? 12 : 5,
                shadowColor: node.id === center ? 'rgba(201,168,76,0.5)' : 'rgba(0,0,0,0.2)'
            },
            label: {
                show: node.id === center || node.doc_count > 5,
                fontSize: node.id === center ? 14 : 11,
                fontWeight: node.id === center ? 'bold' : 'normal',
                color: node.id === center ? '#D4A843' : '#DDC9AD'
            },
            category: node.category || '',
            nodeType: nodeType
        };
    });

    // 转换边数据
    var edges = data.edges.map(function(edge) {
        var relColor = KG_RELATION_COLORS[edge.relation] || '#5A5A5A';
        return {
            source: edge.source,
            target: edge.target,
            value: edge.relation,
            lineStyle: {
                color: relColor,
                width: Math.max(1, (edge.weight || 0.5) * 4),
                curveness: 0.2,
                opacity: 0.7
            },
            label: {
                show: true,
                formatter: edge.relation,
                fontSize: 10,
                color: '#B5ADA7',
                backgroundColor: 'rgba(30,18,12,0.85)',
                padding: [2, 6],
                borderRadius: 4
            }
        };
    });

    var option = {
        title: {
            text: center,
            subtext: data.node_count + ' 节点 · ' + data.edge_count + ' 条关系',
            left: 'center',
            top: 10,
            textStyle: {
                fontSize: 16,
                color: '#DDC9AD',
                fontFamily: 'Noto Serif SC, serif'
            },
            subtextStyle: {
                fontSize: 12,
                color: '#8B8682'
            }
        },
        tooltip: {
            trigger: 'item',
            formatter: function(params) {
                if (params.dataType === 'node') {
                    var node = params.data;
                    var typeLabel = node.nodeType;
                    var color = KG_TYPE_COLORS[node.nodeType] || '#8B8682';
                    return '<div style="color:#DDC9AD;">' +
                           '<strong style="font-size:1.1em;color:#D4A843;">' + node.name + '</strong><br/>' +
                           '类型: <span style="color:' + color + ';">' + typeLabel + '</span><br/>' +
                           '分类: ' + (node.category || '-') + '<br/>' +
                           '相关文档: ' + (node.value || 0) +
                           '</div>';
                }
                if (params.dataType === 'edge') {
                    return '<div style="color:#DDC9AD;">' +
                           params.data.source + ' → ' + params.data.target + '<br/>' +
                           '关系: ' + params.data.value +
                           '</div>';
                }
                return '';
            },
            backgroundColor: 'rgba(30,18,12,0.92)',
            borderColor: 'rgba(201,168,76,0.3)',
            borderWidth: 1,
            padding: [10, 15]
        },
        series: [{
            type: 'graph',
            layout: 'force',
            force: {
                repulsion: 350,
                edgeLength: [80, 220],
                layoutAnimation: true,
                friction: 0.1
            },
            roam: true,
            draggable: true,
            data: nodes,
            edges: edges,
            categories: [],
            focusNodeAdjacency: true,
            edgeSymbol: ['none', 'arrow'],
            edgeSymbolSize: [0, 8],
            label: {
                show: true,
                position: 'bottom',
                formatter: function(params) {
                    return params.data.name;
                }
            },
            emphasis: {
                focus: 'adjacency',
                lineStyle: {
                    width: 4
                }
            },
            lineStyle: {
                color: 'source',
                curveness: 0.2
            },
            itemStyle: {
                borderColor: 'rgba(255,255,255,0.2)',
                borderWidth: 1,
                shadowBlur: 5,
                shadowColor: 'rgba(0,0,0,0.3)'
            }
        }]
    };

    chart.setOption(option);

    // 点击节点加载更深层子图
    chart.on('click', function(params) {
        if (params.dataType === 'node' && params.data.id !== center) {
            expandKGNode(chart, data, params.data.id, center);
        }
    });

    window.addEventListener('resize', function() {
        chart.resize();
    });
}

/**
 * 展开节点到depth=2（动态加载）
 */
function expandKGNode(chart, currentData, nodeId, center) {
    fetch('/api/knowledge/subgraph?entity=' + encodeURIComponent(nodeId) + '&depth=1')
        .then(function(response) { return response.json(); })
        .then(function(newData) {
            if (!newData.nodes || newData.nodes.length <= 1) return;

            var existingIds = {};
            currentData.nodes.forEach(function(n) { existingIds[n.id] = true; });

            newData.nodes.forEach(function(n) {
                if (!existingIds[n.id]) {
                    currentData.nodes.push(n);
                    existingIds[n.id] = true;
                }
            });

            var existingEdges = {};
            currentData.edges.forEach(function(e) {
                existingEdges[e.source + '\u2192' + e.target + '\u2192' + e.relation] = true;
            });
            newData.edges.forEach(function(e) {
                var key = e.source + '\u2192' + e.target + '\u2192' + e.relation;
                if (!existingEdges[key]) {
                    currentData.edges.push(e);
                    existingEdges[key] = true;
                }
            });

            currentData.node_count = currentData.nodes.length;
            currentData.edge_count = currentData.edges.length;

            renderKnowledgeGraph(document.getElementById('kg-chart'), currentData, center);
        })
        .catch(function(err) {
            console.warn('展开节点失败:', err);
        });
}

// ==================== 高德地图 ====================

/**
 * 高德地图实例（全局保持引用）
 */
var amapInstance = null;
var amapMarkers = [];

/**
 * 渲染搜索结果的景区地图图钉
 * 从全局变量 searchResults 中读取有经纬度的结果
 */
function renderMapMarkers() {
    var container = document.getElementById('map-container');
    if (!container) return;

    // 隐藏 "加载中" 覆盖层
    var overlay = document.getElementById('map-empty-overlay');
    if (overlay) {
        overlay.style.display = 'none';
    }

    // 过滤有经纬度的结果
    var geoResults = [];
    if (typeof searchResults !== 'undefined' && searchResults.length > 0) {
        for (var i = 0; i < searchResults.length; i++) {
            var r = searchResults[i];
            if (r.lat && r.lng) {
                geoResults.push(r);
            }
        }
    }

    // 等待地图 API 加载
    if (typeof AMap === 'undefined') {
        // API 尚未加载完成，1 秒后重试
        setTimeout(renderMapMarkers, 1000);
        return;
    }

    // 初始化地图（仅一次）
    if (!amapInstance) {
        // 西安市中心坐标
        var center = [108.9400, 34.2610];

        amapInstance = new AMap.Map('map-container', {
            zoom: 11,
            center: center,
            mapStyle: 'amap://styles/blue',
            resizeEnable: true,
            showIndoorMap: false
        });
    }

    // 清除旧图钉
    clearMapMarkers();

    // 没有地理数据 → 直接返回
    if (geoResults.length === 0) {
        return;
    }

    // 创建新图钉
    for (var j = 0; j < geoResults.length; j++) {
        (function(idx) {
            var item = geoResults[idx];
            var position = [item.lng, item.lat];

            // 构建 InfoWindow 内容
            var infoContent = '<div class="map-marker-title">' + escapeHtml(item.title) + '</div>';
            if (item.address) {
                infoContent += '<div class="map-marker-info">📍 ' + escapeHtml(item.address) + '</div>';
            }
            if (item.ticket) {
                infoContent += '<div class="map-marker-info">🎫 ' + escapeHtml(item.ticket) + '</div>';
            }
            if (item.rating) {
                infoContent += '<div class="map-marker-info">⭐ 评分: ' + escapeHtml(item.rating) + '</div>';
            }

            var marker = new AMap.Marker({
                position: position,
                title: item.title,
                offset: new AMap.Pixel(-13, -30),
                animation: 'AMAP_ANIMATION_DROP'
            });

            var infoWindow = new AMap.InfoWindow({
                content: infoContent,
                offset: new AMap.Pixel(0, -30),
                closeWhenClickMap: true,
                isCustom: false
            });

            marker.on('click', function(e) {
                infoWindow.open(amapInstance, e.target.getPosition());
            });

            amapMarkers.push(marker);
        })(j);
    }

    // 批量添加到地图
    amapInstance.add(amapMarkers);

    // 自动调整视野，让所有图钉可见
    if (amapMarkers.length > 0) {
        amapInstance.setFitView(amapMarkers, false, [50, 50, 50, 50]);
    }
}

/**
 * 清除地图上所有图钉
 */
function clearMapMarkers() {
    if (amapInstance && amapMarkers.length > 0) {
        amapInstance.remove(amapMarkers);
    }
    amapMarkers = [];
}

// ==================== 智能行程规划（AI Planner） ====================

/**
 * 全局行程数据引用（用于地图折线绘制）
 */
var currentItineraryData = null;
var amapPolylines = [];

/**
 * 清除地图上所有行程折线
 */
function clearItineraryPolylines() {
    if (amapInstance && amapPolylines.length > 0) {
        amapInstance.remove(amapPolylines);
    }
    amapPolylines = [];
}

/**
 * 调用后端行程规划 API
 */
function fetchItinerary() {
    var btn = document.getElementById('ai-planner-btn');
    var panel = document.getElementById('itinerary-panel');
    var loading = document.getElementById('itinerary-loading');
    var content = document.getElementById('itinerary-content');

    if (!btn || !panel) return;

    // 获取当前查询词
    var queryText = '';
    if (typeof query !== 'undefined' && query) {
        queryText = query;
    } else {
        var searchInput = document.querySelector('.search-input');
        if (searchInput) queryText = searchInput.value.trim();
    }

    if (!queryText) {
        content.innerHTML = '<div class="itinerary-error">请在搜索框输入行程需求</div>';
        panel.style.display = 'block';
        return;
    }

    // 显示加载状态
    btn.disabled = true;
    btn.textContent = '规划中...';
    panel.style.display = 'block';
    loading.style.display = 'flex';
    content.innerHTML = '';

    // 调用后端 API
    fetch('/api/itinerary_planner', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query: queryText })
    })
    .then(function(resp) { return resp.json(); })
    .then(function(data) {
        loading.style.display = 'none';
        btn.disabled = false;
        btn.textContent = '\u2728 智能行程规划';

        if (data.error) {
            content.innerHTML = '<div class="itinerary-error">' + escapeHtml(data.error) + '</div>';
            return;
        }

        if (!data.itinerary || data.itinerary.length === 0) {
            content.innerHTML = '<div class="itinerary-error">暂无法生成行程，请尝试更具体的描述</div>';
            return;
        }

        // 保存全局引用
        currentItineraryData = data;

        // 渲染时间轴
        renderItineraryTimeline(data);

        // 在地图上绘制路线
        drawItineraryLines(data);

        // 滚动到地图区域
        var mapContainer = document.getElementById('map-container');
        if (mapContainer) {
            mapContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
    })
    .catch(function(err) {
        loading.style.display = 'none';
        btn.disabled = false;
        btn.textContent = '\u2728 智能行程规划';
        content.innerHTML = '<div class="itinerary-error">请求失败: ' + escapeHtml(err.message) + '</div>';
    });
}

/**
 * 渲染行程时间轴（左侧边栏）
 */
function renderItineraryTimeline(data) {
    var content = document.getElementById('itinerary-content');
    if (!content) return;

    var theme = data.theme || '西安精华游';
    var days = data.days || 0;

    var html = '';

    // 主题头部
    html += '<div class="itinerary-header">';
    html += '  <div class="itinerary-theme">' + escapeHtml(theme) + '</div>';
    html += '  <div class="itinerary-days">' + days + '天 · ';

    // 偏好标签
    if (data.preferences && data.preferences.length > 0) {
        for (var p = 0; p < data.preferences.length; p++) {
            html += '<span class="itinerary-pref-tag">' + escapeHtml(data.preferences[p]) + '</span>';
        }
    }
    html += '  </div>';
    html += '</div>';

    // 遍历每天
    for (var d = 0; d < data.itinerary.length; d++) {
        var dayData = data.itinerary[d];
        var dayNum = dayData.day;
        var dayTitle = dayData.title || ('第' + dayNum + '天');
        var activities = dayData.activities || [];

        html += '<div class="timeline-day">';
        html += '  <div class="timeline-day-header">';
        html += '    <span class="timeline-day-badge">Day ' + dayNum + '</span>';
        html += '    <span class="timeline-day-title">' + escapeHtml(dayTitle) + '</span>';
        html += '  </div>';
        html += '  <div class="timeline-activities">';

        // 当天活动列表
        for (var a = 0; a < activities.length; a++) {
            var act = activities[a];
            var typeClass = 'act-type-' + (act.type === '美食' ? 'food' : 'attraction');

            html += '  <div class="timeline-activity">';
            html += '    <div class="timeline-dot"></div>';
            html += '    <div class="timeline-time">' + escapeHtml(act.time) + '</div>';
            html += '    <div class="timeline-poi">';
            html += '      <div class="timeline-poi-name">';
            html += '        <span class="timeline-seq-badge">' + (a + 1) + '</span>';
            html +=          escapeHtml(act.poi_name);
            html += '      </div>';
            html += '      <div class="timeline-poi-meta">';
            html += '        <span class="' + typeClass + '">' + escapeHtml(act.type) + '</span>';
            if (act.address) {
                html += '        <span class="timeline-addr">' + escapeHtml(act.address.slice(0, 20)) + '</span>';
            }
            html += '      </div>';
            html += '    </div>';
            html += '  </div>';
        }

        html += '  </div>';
        html += '</div>';
    }

    content.innerHTML = html;
}

/**
 * 行程折线颜色（按天索引）
 */
var ITINERARY_LINE_COLORS = ['#FF9900', '#00CCFF', '#FF6B6B', '#51CF66', '#CC99FF'];

/**
 * 在地图上绘制多天行程路线折线（带方向箭头 + 数字图钉）
 * 使用高德 AMap.Polyline + showDir 方向箭头
 */
function drawItineraryLines(data) {
    if (!amapInstance || !data || !data.itinerary) return;

    // Step 1: 清除旧图钉和旧折线
    clearMapMarkers();
    clearItineraryPolylines();

    var allMapItems = [];  // 用于 setFitView

    // Step 2: 遍历每天的行程
    for (var d = 0; d < data.itinerary.length; d++) {
        var dayData = data.itinerary[d];
        var activities = dayData.activities || [];
        if (activities.length < 1) continue;

        // 提取该天所有坐标（按时间顺序）
        var path = [];
        for (var a = 0; a < activities.length; a++) {
            var act = activities[a];
            if (act.lng && act.lat) {
                path.push([act.lng, act.lat]);
            }
        }
        if (path.length < 2) continue;  // 至少需要 2 点才成线

        // 颜色：按天索引取色
        var color = ITINERARY_LINE_COLORS[d % ITINERARY_LINE_COLORS.length];

        // Step 3: 创建带方向箭头的折线（AMap.Polyline）
        // 关键参数：
        //   showDir: true  → 显示方向箭头（高德 v2.0 支持）
        //   lineJoin: 'round' → 拐角圆润
        //   strokeWeight: 5 → 线宽
        //   strokeOpacity: 0.85 → 不透明度
        var polyline = new AMap.Polyline({
            path: path,
            showDir: true,              // 显示向前流动的方向箭头
            lineJoin: 'round',          // 拐角圆润
            strokeColor: color,         // 线条颜色（每天不同）
            strokeWeight: 5,            // 线宽
            strokeOpacity: 0.85,        // 不透明度
            strokeStyle: 'solid',
            borderWeight: 0,
            geodesic: true              // 使用测地线（更真实的球面路径）
        });

        amapPolylines.push(polyline);
        allMapItems.push(polyline);

        // Step 4: 创建数字序号图钉（自定义 content HTML）
        for (var a2 = 0; a2 < activities.length; a2++) {
            var act2 = activities[a2];
            if (!act2.lng || !act2.lat) continue;

            // 序号：跨天连续编号，或每天从 1 开始（使用每天从 1 开始更清晰）
            var seqNum = a2 + 1;

            // 自定义标号 HTML 图钉
            var markerContent = '<div class="itinerary-marker-num" style="' +
                'background: ' + color + '; ' +
                'width: 26px; height: 26px; ' +
                'border-radius: 50%; ' +
                'display: flex; align-items: center; justify-content: center; ' +
                'font-size: 13px; font-weight: bold; color: #1A1A1A; ' +
                'box-shadow: 0 2px 8px rgba(0,0,0,0.5); ' +
                'border: 2px solid rgba(255,255,255,0.8);' +
                '">' + seqNum + '</div>';

            var marker = new AMap.Marker({
                position: [act2.lng, act2.lat],
                content: markerContent,
                offset: new AMap.Pixel(-13, -13),
                zIndex: 100 + d,
                title: act2.poi_name
            });

            // InfoWindow：点击显示景点详情
            var infoHtml = '<div class="map-marker-title">' +
                escapeHtml(act2.poi_name) + '</div>';
            if (act2.address) {
                infoHtml += '<div class="map-marker-info">' + escapeHtml(act2.address) + '</div>';
            }
            var infoWindow = new AMap.InfoWindow({
                content: infoHtml,
                offset: new AMap.Pixel(0, -20),
                closeWhenClickMap: true
            });

            (function(m, iw) {
                m.on('click', function(e) {
                    iw.open(amapInstance, e.target.getPosition());
                });
            })(marker, infoWindow);

            amapMarkers.push(marker);
            allMapItems.push(marker);
        }
    }

    // Step 5: 批量添加到地图
    amapInstance.add(amapMarkers);
    amapInstance.add(amapPolylines);

    // Step 6: 自动缩放视野，显示所有图钉和路线
    if (allMapItems.length > 0) {
        amapInstance.setFitView(allMapItems, false, [60, 60, 60, 60]);
    }
}

// ==================== 键盘 & 鼠标交互 ====================

// ESC键关闭弹窗
document.addEventListener('keydown', function(e) {
    if (e.key === 'Escape') {
        closeModal();
        closeKGModal();
    }
});

// 点击文档弹窗外部关闭
document.addEventListener('click', function(e) {
    var modal = document.getElementById('doc-modal');
    if (modal && modal.style.display === 'flex' && e.target === modal) {
        closeModal();
    }

    var kgModal = document.getElementById('kg-modal');
    if (kgModal && kgModal.style.display === 'flex' && e.target === kgModal) {
        closeKGModal();
    }
});

// ==================== 初始化 ====================

/**
 * 页面初始化
 */
function initPage() {
    // 导航系统初始化
    initNavSystem();

    // 首页 - 分类导航渲染
    renderCategories();

    // 首页 - 快速搜索标签渲染
    renderQuickTags();

    // 搜索联想
    setupSearchSuggestions();

    // 索引页 - 渲染词云
    var wordcloudEl = document.getElementById('wordcloud-chart');
    if (wordcloudEl && typeof globalKeywords !== 'undefined' && globalKeywords.length > 0) {
        renderWordCloud('wordcloud-chart', globalKeywords);
    }

    // 搜索结果页 - 渲染聚类柱状图
    if (typeof clusterLabels !== 'undefined' && clusterLabels.length > 0) {
        renderClusterChart('cluster-chart', clusterLabels);
    }

    // 搜索结果页 - 渲染结果词云
    var resultWordcloudEl = document.getElementById('result-wordcloud');
    if (resultWordcloudEl) {
        if (typeof globalKeywords !== 'undefined' && globalKeywords.length > 0) {
            renderWordCloud('result-wordcloud', globalKeywords);
        }
    }

    // 搜索结果页 - 渲染高德地图图钉
    renderMapMarkers();
}

// DOM加载完成后初始化
document.addEventListener('DOMContentLoaded', function() {
    initPage();
});
