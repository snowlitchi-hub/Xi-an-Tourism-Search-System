# -*- coding: utf-8 -*-
"""
西安旅游智能检索系统 — 高德地理编码（Geocoding）脚本
=====================================================
功能：读取 tupu_data8.csv，对每条景区记录调用高德地理编码 API，
      将地址或景区名称转换为经纬度，输出为 tupu_data8_with_geo.csv。

使用前请确保：
  1. 已申请高德 Web 服务 Key（用于服务端 API 调用）
  2. 网络环境可正常访问高德 API

高德地理编码 API 限制：
  - 个人开发者 QPS = 5（即每秒最多 5 次请求）
  - 每日调用量限制因开发者认证等级而异

Author: AI Assistant
Date: 2026-06-12
"""

import csv
import time
import json
import os
import sys
import urllib.request
import urllib.parse
import urllib.error
import logging

# ==================== 配置 ====================

# 高德 Web 服务 Key（用于服务端地理编码 API）
AMAP_WEB_KEY = "9c82755cf4afecc471d93897ea4d7bda"

# 文件路径
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INPUT_CSV = os.path.join(DATA_DIR, "tupu_data8.csv")
OUTPUT_CSV = os.path.join(DATA_DIR, "tupu_data8_with_geo.csv")

# 请求间隔（秒），避免触发 QPS 限制
# 高德个人免费版 QPS=1 → 至少间隔 1 秒，保守设为 1.2 秒
REQUEST_INTERVAL = 1.2

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)


# ==================== 地理编码函数 ====================

def geocode_address(address: str) -> dict | None:
    """
    调用高德地理编码 API v3，将地址文本转换为经纬度。

    API 文档: https://lbs.amap.com/api/webservice/guide/api/georegeo

    参数:
        address: 地址或景区名称文本

    返回:
        {"lng": float, "lat": float} 或 None（解析失败时）
    """
    if not address or not address.strip():
        return None

    url = "https://restapi.amap.com/v3/geocode/geo"
    params = {
        "key": AMAP_WEB_KEY,
        "address": address.strip(),
        "city": "西安",  # 限定城市范围，提高精度
        "output": "JSON"
    }

    full_url = url + "?" + urllib.parse.urlencode(params)

    try:
        with urllib.request.urlopen(full_url, timeout=10) as resp:
            body = resp.read().decode("utf-8")
            data = json.loads(body)

        if data.get("status") != "1":
            info = data.get("info", "未知错误")
            if "QPS" in info or "LIMIT" in info:
                logger.warning(f"  QPS 超限，等待 3 秒后重试: {address[:20]}...")
                time.sleep(3)
                # 递归重试一次
                return geocode_address(address)
            logger.warning(f"  API 返回错误: {info} (address={address})")
            return None

        geocodes = data.get("geocodes", [])
        if not geocodes:
            logger.warning(f"  无地理编码结果: {address}")
            return None

        # 取第一个（最匹配的）结果
        location = geocodes[0].get("location", "")
        if not location:
            return None

        parts = location.split(",")
        if len(parts) != 2:
            return None

        return {
            "lng": round(float(parts[0]), 6),
            "lat": round(float(parts[1]), 6)
        }

    except urllib.error.HTTPError as e:
        logger.error(f"  HTTP 错误 {e.code}: {address}")
    except urllib.error.URLError as e:
        logger.error(f"  网络错误: {e.reason} (address={address})")
    except json.JSONDecodeError:
        logger.error(f"  JSON 解析失败: {address}")
    except Exception as e:
        logger.error(f"  未知错误: {e} (address={address})")

    return None


def build_search_text(row: dict) -> str:
    """
    构建地理编码查询文本。
    优先使用「地址」列，若地址为空则回退到「景点」列（景区名称）。
    """
    address = row.get("地址", "").strip()
    if address and len(address) > 2:
        return address
    # 回退：景点名 + "西安" 提高精度
    name = row.get("景点", "").strip()
    if name:
        return f"{name}(西安)"
    return ""


# ==================== 主流程 ====================

def main():
    logger.info("=" * 60)
    logger.info("高德地理编码脚本启动")
    logger.info(f"输入文件: {INPUT_CSV}")
    logger.info(f"输出文件: {OUTPUT_CSV}")
    logger.info(f"请求间隔: {REQUEST_INTERVAL}s")
    logger.info("=" * 60)

    # 1. 读取原始 CSV
    if not os.path.exists(INPUT_CSV):
        logger.error(f"输入文件不存在: {INPUT_CSV}")
        sys.exit(1)

    with open(INPUT_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # 清除列名中的 BOM 字符（该 CSV 文件有双重 BOM: \ufeff\ufeff景点）
        reader.fieldnames = [col.replace('\ufeff', '') for col in reader.fieldnames]
        rows = list(reader)

    total = len(rows)
    logger.info(f"共读取 {total} 条景区记录")

    # 2. 逐条地理编码
    success_count = 0
    fail_count = 0
    fieldnames = reader.fieldnames + ["lng", "lat"]

    with open(OUTPUT_CSV, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, row in enumerate(rows, 1):
            search_text = build_search_text(row)

            if search_text:
                # 调用高德 API
                result = geocode_address(search_text)
                if result:
                    row["lng"] = result["lng"]
                    row["lat"] = result["lat"]
                    success_count += 1
                else:
                    row["lng"] = ""
                    row["lat"] = ""
                    fail_count += 1
            else:
                row["lng"] = ""
                row["lat"] = ""
                fail_count += 1

            writer.writerow(row)

            # 打印进度（每 20 条或最后一条）
            if idx % 20 == 0 or idx == total:
                logger.info(
                    f"  进度 [{idx}/{total}] "
                    f"成功={success_count} 失败={fail_count} "
                    f"({idx/total*100:.1f}%)"
                )

            # 限速：避免触发高德 QPS 限制
            time.sleep(REQUEST_INTERVAL)

    # 3. 汇总统计
    logger.info("=" * 60)
    logger.info(f"地理编码完成!")
    logger.info(f"  总记录: {total}")
    logger.info(f"  成功: {success_count} ({success_count/total*100:.1f}%)")
    logger.info(f"  失败: {fail_count} ({fail_count/total*100:.1f}%)")
    logger.info(f"  输出文件: {OUTPUT_CSV}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
