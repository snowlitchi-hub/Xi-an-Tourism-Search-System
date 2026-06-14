# -*- coding: utf-8 -*-
"""
智能行程规划器 — 西安旅游智能检索系统
========================================
基于 "NLP 意图解析 + 空间聚类 + 规则模板" 的混合推荐策略。

核心流程：
  1. 意图解析：从用户自然语言查询中提取天数、偏好、实体
  2. 锚点召回：用 BM25 检索 + 坐标匹配定位核心景点
  3. 智能填充：用同类别高评分景点补充不足
  4. 空间聚类：按经纬度距离将景点分配到各天
  5. 时间轴生成：分配粗略时间节点
  6. JSON 组装：返回结构化多日行程
"""

import re
import math
import logging
import random

logger = logging.getLogger(__name__)


# ==================== 常量与配置 ====================

# 西安热门景点名称列表（用于实体识别回退）
XI_AN_HOT_SPOTS = [
    "兵马俑", "秦始皇帝陵博物院", "华清宫", "华清池", "大雁塔", "小雁塔",
    "西安城墙", "城墙", "钟楼", "鼓楼", "回民街", "大唐不夜城", "大唐芙蓉园",
    "陕西历史博物馆", "西安博物院", "碑林博物馆", "半坡博物馆",
    "大明宫", "曲江池", "兴庆宫", "长恨歌", "永宁门", "洒金桥",
    "青龙寺", "广仁寺", "大兴善寺", "书院门", "德福巷", "骊山",
    "秦始皇陵", "汉阳陵", "乾陵", "法门寺", "华山"
]

# 偏好关键词映射
PREFERENCE_KEYWORDS = {
    "历史": ["历史", "古迹", "文化", "文物", "考古", "博物馆"],
    "美食": ["美食", "小吃", "吃", "餐饮", "饭", "好吃", "味道", "特色小吃"],
    "自然": ["自然", "风景", "山水", "公园", "森林", "湖"],
    "购物": ["购物", "买", "逛街", "商业", "商场", "特产"],
    "亲子": ["亲子", "孩子", "家庭", "儿童", "小孩"],
    "摄影": ["摄影", "拍照", "拍摄", "照片", "打卡", "网红"],
    "宗教": ["寺庙", "佛教", "道教", "宗教", "祈福"],
    "休闲": ["休闲", "放松", "度假", "漫游", "闲逛"]
}

# 每日默认时间槽
DEFAULT_TIME_SLOTS = [
    ("09:00", "上午"),
    ("10:30", "上午"),
    ("12:00", "午餐"),
    ("14:00", "下午"),
    ("15:30", "下午"),
    ("18:00", "晚餐"),
    ("20:00", "晚间")
]

# 行程主题模板
THEME_TEMPLATES = {
    "历史": "历史探秘",
    "美食": "美食之旅",
    "自然": "自然风光",
    "购物": "购物休闲",
    "亲子": "亲子欢乐",
    "摄影": "摄影打卡",
    "宗教": "文化祈福",
    "休闲": "休闲漫游"
}

# 每日标题模板
DAY_TITLE_TEMPLATES = [
    ["东线", "西线", "南线", "北线", "中线"],
    ["经典", "精华", "深度", "休闲", "文化"],
]


# ==================== 工具函数 ====================

def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """
    计算两点间的球面距离（单位：公里）
    使用 Haversine 公式
    """
    R = 6371  # 地球半径（公里）
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlng / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def extract_intent(query: str) -> dict:
    """
    从用户自然语言查询中提取行程意图。

    参数:
        query: 用户输入文本，如 "西安2天想去兵马俑和吃美食"

    返回:
        {
            "days": int,           # 提取的天数（默认2）
            "preferences": list,   # 偏好标签列表
            "entities": list       # 明确提及的景点实体名
        }
    """
    days = 2  # 默认2天
    preferences = []
    entities = []

    if not query:
        return {"days": days, "preferences": preferences, "entities": entities}

    # 1. 提取天数：匹配 "N天"、"N日游"、"N天游" 等模式
    day_patterns = [
        r"(\d+)\s*天",
        r"(\d+)\s*日\s*(?:游|行程|游玩)?",
        r"(\d+)\s*天\s*(?:游|行程|游玩)?",
    ]
    for pattern in day_patterns:
        match = re.search(pattern, query)
        if match:
            days = int(match.group(1))
            days = max(1, min(days, 7))  # 限制 1-7 天
            break

    # 2. 提取偏好
    for pref, keywords in PREFERENCE_KEYWORDS.items():
        for kw in keywords:
            if kw in query:
                preferences.append(pref)
                break

    # 如果没有任何偏好匹配，默认添加"历史"和"美食"
    if not preferences:
        preferences = ["历史", "美食"]

    # 3. 提取明确提及的景点实体
    # 优先匹配热点名称（按长度降序，避免短名错误匹配）
    sorted_spots = sorted(XI_AN_HOT_SPOTS, key=len, reverse=True)
    for spot in sorted_spots:
        if spot in query:
            entities.append(spot)
            # 从 query 中移除已匹配部分，避免子串重复匹配
            query = query.replace(spot, "", 1)

    # 去重（保留顺序）
    seen = set()
    unique_entities = []
    for e in entities:
        if e not in seen:
            seen.add(e)
            unique_entities.append(e)
    entities = unique_entities

    logger.info(f"意图解析: query='{query}', days={days}, preferences={preferences}, entities={entities}")
    return {"days": days, "preferences": preferences, "entities": entities}


# ==================== 候选集生成 ====================

def retrieve_anchor_pois(entities: list, search_module) -> list:
    """
    利用 BM25 检索模块获取锚点景点的详细信息（含坐标）。

    参数:
        entities: 用户明确提到的景点名称列表
        search_module: SearchModule 实例

    返回:
        [{"title": ..., "lat": ..., "lng": ..., "category": ..., ...}, ...]
    """
    anchor_pois = []
    seen_titles = set()

    for entity in entities:
        # 使用 BM25 搜索
        result = search_module.search(entity, page=1, page_size=10)
        for r in result.get("results", []):
            title = r.get("title", "")
            lat = r.get("lat")
            lng = r.get("lng")

            # 必须包含有效坐标
            if lat and lng and title not in seen_titles:
                # 只保留景点类（attraction）或明确匹配实体名的结果
                if r.get("category") == "attraction" or entity in title:
                    seen_titles.add(title)
                    anchor_pois.append({
                        "title": title,
                        "lat": lat,
                        "lng": lng,
                        "category": r.get("category", "attraction"),
                        "address": r.get("address", ""),
                        "ticket": r.get("ticket", ""),
                        "rating": r.get("rating", ""),
                        "bm25_score": r.get("bm25_score", 0),
                        "source": "anchor"
                    })

    logger.info(f"锚点召回: {len(anchor_pois)} 个景点")
    return anchor_pois


def supplement_pois(anchor_pois: list, preference: str, search_module,
                    target_count: int = 6) -> list:
    """
    智能填充：如果锚点不足，按偏好类别补充高评分景点。

    参数:
        anchor_pois: 已有的锚点 POI 列表
        preference: 偏好类型（用于选择补充类别）
        search_module: SearchModule 实例
        target_count: 目标 POI 总数

    返回:
        合并后的 POI 列表
    """
    # 如果已有足够 POI，不需要补充
    if len(anchor_pois) >= target_count:
        return anchor_pois[:target_count]

    # 偏好 → 搜索分类映射
    pref_to_category = {
        "历史": "attraction",
        "美食": "food",
        "自然": "attraction",
        "购物": "shopping",
        "亲子": "attraction",
        "摄影": "attraction",
        "宗教": "attraction",
        "休闲": "attraction",
    }
    category = pref_to_category.get(preference, "attraction")

    # 获取已有标题，避免重复
    existing_titles = {p["title"] for p in anchor_pois}

    # 用分类搜索获取候选
    supplement = []
    try:
        result = search_module.search("", category=category, page=1, page_size=30)
        candidates = result.get("results", [])

        # 按最终评分降序
        candidates.sort(key=lambda x: -x.get("final_score", 0))

        for r in candidates:
            title = r.get("title", "")
            lat = r.get("lat")
            lng = r.get("lng")

            if lat and lng and title not in existing_titles:
                existing_titles.add(title)
                supplement.append({
                    "title": title,
                    "lat": lat,
                    "lng": lng,
                    "category": r.get("category", category),
                    "address": r.get("address", ""),
                    "ticket": r.get("ticket", ""),
                    "rating": r.get("rating", ""),
                    "bm25_score": r.get("bm25_score", 0),
                    "source": "supplement"
                })

                needed = target_count - len(anchor_pois) - len(supplement)
                if needed <= 0:
                    break
    except Exception as e:
        logger.warning(f"智能填充失败: {e}")

    logger.info(f"智能填充: 补充了 {len(supplement)} 个景点 (类别={category})")
    return anchor_pois + supplement


# ==================== 空间聚类算法 ====================

def cluster_by_day(pois: list, days: int) -> list:
    """
    基于地理距离的贪心聚类算法。
    将 POI 按空间邻近性分配到各天，确保同一天的景点地理位置集中。

    算法思路：
      1. 按评分降序排列，将锚点（用户指定）优先分配
      2. 第一个景点分到 Day 1
      3. 后续景点计算到每个已有簇质心的距离，分配到最近的簇
      4. 确保每晚景点数均衡（大致 ceil(n/days) 个/天）

    参数:
        pois: POI 列表，每项含 lat, lng, title
        days: 行程天数

    返回:
        [{"day": 1, "title": "东线经典", "activities": [poi1, poi2, ...]}, ...]
    """
    if not pois:
        return []

    n = len(pois)
    max_per_day = math.ceil(n / days)

    # 1. 按评分降序排列（高评分锚点优先分配）
    sorted_pois = sorted(pois, key=lambda p: -p.get("bm25_score", 0))

    # 2. 初始化聚类结果
    clusters = [[] for _ in range(days)]
    cluster_centroids = [None] * days  # (avg_lat, avg_lng)

    # 3. 贪心分配
    for poi in sorted_pois:
        best_day = -1
        best_dist = float("inf")

        # 找到最近的已有簇
        for d in range(days):
            # 如果该天已满，跳过
            if len(clusters[d]) >= max_per_day:
                continue

            if cluster_centroids[d] is None:
                # 空簇，距离为 0（无限吸引第一个点）
                dist = 0
            else:
                # 计算到簇质心的距离
                centroid_lat, centroid_lng = cluster_centroids[d]
                dist = haversine(
                    poi["lat"], poi["lng"],
                    centroid_lat, centroid_lng
                )

            if dist < best_dist:
                best_dist = dist
                best_day = d

        # 如果所有天都满了（理论不会发生），分配到最少的天
        if best_day == -1:
            day_counts = [len(c) for c in clusters]
            best_day = day_counts.index(min(day_counts))

        # 加入簇
        clusters[best_day].append(poi)

        # 更新簇质心
        c_pois = clusters[best_day]
        avg_lat = sum(p["lat"] for p in c_pois) / len(c_pois)
        avg_lng = sum(p["lng"] for p in c_pois) / len(c_pois)
        cluster_centroids[best_day] = (avg_lat, avg_lng)

    # 4. 生成每日时间轴和标题
    itinerary = []
    for d in range(days):
        day_pois = clusters[d]
        if not day_pois:
            continue

        # 为当天 POI 分配时间槽
        activities = assign_time_slots(day_pois, d)

        # 生成标题
        day_title = generate_day_title(day_pois, d)

        itinerary.append({
            "day": d + 1,
            "title": day_title,
            "activities": activities
        })

    logger.info(f"空间聚类完成: {len(itinerary)} 天, {sum(len(d['activities']) for d in itinerary)} 个活动")
    return itinerary


def assign_time_slots(day_pois: list, day_index: int) -> list:
    """
    为一天内的景点分配时间节点。
    使用模板时间槽，按景点类型分配合理的时间段。
    """
    activities = []

    # 按来源排序：锚点优先排在前面
    sorted_pois = sorted(day_pois, key=lambda p: (
        0 if p.get("source") == "anchor" else 1,
        -p.get("bm25_score", 0)
    ))

    for i, poi in enumerate(sorted_pois):
        # 从模板中取时间槽（循环）
        time_slot = DEFAULT_TIME_SLOTS[i % len(DEFAULT_TIME_SLOTS)]
        time_str = time_slot[0]  # 如 "09:00"
        period = time_slot[1]    # 如 "上午"

        # 微调时间避免重复
        if i > 0 and activities[-1]["time"] == time_str:
            # 加 15 分钟偏移
            h, m = map(int, time_str.split(":"))
            m += 15 * (i // len(DEFAULT_TIME_SLOTS))
            if m >= 60:
                h += m // 60
                m = m % 60
            time_str = f"{h:02d}:{m:02d}"

        # 确定类型标签
        poi_type = poi.get("category", "attraction")
        type_label = {
            "attraction": "景区",
            "food": "美食",
            "shopping": "购物",
            "hotel": "住宿",
            "transport": "交通",
            "guide": "攻略"
        }.get(poi_type, "景点")

        activities.append({
            "time": time_str,
            "period": period,
            "poi_name": poi["title"],
            "lat": poi["lat"],
            "lng": poi["lng"],
            "type": type_label,
            "address": poi.get("address", ""),
            "ticket": poi.get("ticket", ""),
            "rating": poi.get("rating", "")
        })

    return activities


def generate_day_title(day_pois: list, day_index: int) -> str:
    """
    根据当天景点生成标题。
    """
    # 用景点位置特征推断方向
    if day_pois:
        avg_lng = sum(p["lng"] for p in day_pois) / len(day_pois)
        # 西安市中心经度约 108.94
        if avg_lng > 109.1:
            direction = "东线"
        elif avg_lng < 108.8:
            direction = "西线"
        elif avg_lng > 108.95:
            direction = "南线"
        else:
            direction = "城内"

        # 检测是否有美食类
        has_food = any(p.get("category") == "food" for p in day_pois)

        if has_food:
            style = "美食"
        elif any("历史" in p.get("category", "") or "博物" in p.get("title", "") for p in day_pois):
            style = "文化"
        else:
            style = "经典"

        return f"{direction}{style}"
    return f"第{day_index + 1}天"


def generate_theme(preferences: list, itinerary: list) -> str:
    """
    生成行程总主题。
    """
    # 从偏好生成主题
    theme_parts = []
    for pref in preferences:
        if pref in THEME_TEMPLATES:
            theme_parts.append(THEME_TEMPLATES[pref])

    if theme_parts:
        combined = "与".join(theme_parts[:2])
        return f"{combined}"

    return "西安精华游"


# ==================== 主入口 ====================

def plan_itinerary(query: str, search_module) -> dict:
    """
    智能行程规划主入口。

    参数:
        query: 用户输入的自然语言查询
        search_module: SearchModule 实例（用于检索和坐标查询）

    返回:
        结构化行程 JSON
    """
    logger.info(f"=" * 60)
    logger.info(f"智能行程规划启动: query='{query}'")
    logger.info(f"=" * 60)

    # Step 1: 意图解析
    intent = extract_intent(query)
    days = intent["days"]
    preferences = intent["preferences"]
    entities = intent["entities"]

    logger.info(f"Step 1 意图解析: days={days}, preferences={preferences}, entities={entities}")

    # Step 2: 锚点召回
    anchor_pois = retrieve_anchor_pois(entities, search_module)

    # 如果没有明确实体，使用默认推荐关键词搜索景点
    if not entities and not anchor_pois:
        default_query = preferences[0] if preferences else "西安"
        anchor_pois = retrieve_anchor_pois([default_query], search_module)

    logger.info(f"Step 2 锚点召回: {len(anchor_pois)} 个")

    # Step 3: 智能填充（按首要偏好）
    primary_pref = preferences[0] if preferences else "历史"
    # 每天至少 3 个景点 + 额外 2 个填充余量
    target_pois = max(6, days * 3 + 2)
    all_pois = supplement_pois(anchor_pois, primary_pref, search_module, target_pois)
    logger.info(f"Step 3 智能填充: 共 {len(all_pois)} 个候选景点")

    if not all_pois:
        return {
            "query": query,
            "days": days,
            "theme": generate_theme(preferences, []),
            "itinerary": [],
            "error": "未能找到可规划的景点，请尝试更具体的搜索"
        }

    # Step 4: 空间聚类
    itinerary = cluster_by_day(all_pois, days)
    logger.info(f"Step 4 空间聚类: {len(itinerary)} 天行程")

    # Step 5: 生成主题
    theme = generate_theme(preferences, itinerary)
    logger.info(f"Step 5 主题生成: {theme}")

    # Step 6: 组装结果
    result = {
        "query": query,
        "days": len(itinerary),
        "theme": theme,
        "preferences": preferences,
        "entities": entities,
        "itinerary": itinerary
    }

    logger.info(f"行程规划完成: {len(itinerary)} 天, {sum(len(d['activities']) for d in itinerary)} 个景点")
    return result
