# -*- coding: utf-8 -*-
"""
Web应用配置文件 - 西安旅游智能检索系统
继承主配置的所有设置，覆盖Web特定设置
"""

import sys, os

# ==================== 路径配置 ====================
# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 数据目录
DATA_DIR = os.path.join(PROJECT_ROOT, "..", "data")

# 输出数据目录
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# 日志目录
LOG_DIR = os.path.join(PROJECT_ROOT, "log")

# 领域词表（v2版本，含新词回灌）
DOMAIN_WORDS_FILE_V2 = os.path.join(PROJECT_ROOT, "..", "data", "西安特有词汇词表_v2.txt")
DOMAIN_WORDS_FILE = os.path.join(PROJECT_ROOT, "..", "data", "西安特有词汇词表.txt")

# ==================== 主配置导入 ====================
# 从主配置继承所有设置
_main_config_path = os.path.join(PROJECT_ROOT, "config.py")
if os.path.exists(_main_config_path):
    import importlib.util
    _spec = importlib.util.spec_from_file_location("main_config", _main_config_path)
    _main_config = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_main_config)
    # 复制所有非私有属性
    for _key in dir(_main_config):
        if not _key.startswith('_'):
            globals()[_key] = getattr(_main_config, _key)

# ==================== Web特定覆盖 ====================
PAGE_SIZE = 10
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
FLASK_DEBUG = False
CACHE_TIMEOUT = 300

CATEGORY_CN = {
    "attraction": "景区",
    "food": "美食",
    "hotel": "住宿",
    "transport": "交通",
    "shopping": "购物",
    "guide": "攻略"
}
