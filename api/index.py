# -*- coding: utf-8 -*-
"""
Vercel Serverless Function 入口
将 Flask 应用包装为 Vercel Python Runtime 可调用的 WSGI handler
"""
import sys
import os
import logging

# ---- Python 路径配置 ----
# api/index.py 在项目根目录下的 api/ 目录中
# 需要将 code/ 和 code/web_app/ 加入路径
_code_dir = os.path.join(os.path.dirname(__file__), '..', 'code')
_web_app_dir = os.path.join(_code_dir, 'web_app')

sys.path.insert(0, _web_app_dir)
sys.path.insert(0, _code_dir)

# ---- 导入 Flask 应用 ----
from app import app

# ---- 配置日志（Vercel 环境） ----
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# ---- Vercel Python Runtime WSGI handler ----
# Vercel 会自动寻找名为 `handler` 或 `app` 的 WSGI 可调用对象
handler = app
