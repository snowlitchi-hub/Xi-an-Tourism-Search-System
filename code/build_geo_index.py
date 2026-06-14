# -*- coding: utf-8 -*-
"""
构建景区经纬度索引
==================
读取地理编码后的 tupu_data8_with_geo.csv，
生成 name → {lng, lat} 的映射 JSON 文件供搜索模块加载。

前置条件：先运行 geocode_attractions.py 生成 tupu_data8_with_geo.csv
"""

import csv
import json
import os
import sys

# CSV 文件中有大字段（简介等），增加解析限制
csv.field_size_limit(2**31 - 1)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
# 注意：search_module.py 从 code/output/ 加载，必须保持一致
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
INPUT_CSV = os.path.join(DATA_DIR, "tupu_data8_with_geo.csv")
OUTPUT_JSON = os.path.join(OUTPUT_DIR, "attraction_geo.json")


def main():
    if not os.path.exists(INPUT_CSV):
        print(f"[错误] 未找到地理编码文件: {INPUT_CSV}")
        print("请先运行 python geocode_attractions.py 生成该文件。")
        sys.exit(1)

    geo_index = {}

    with open(INPUT_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        # 清除列名中的 BOM 字符
        reader.fieldnames = [col.replace('\ufeff', '') for col in reader.fieldnames]
        total = 0
        success = 0
        for row in reader:
            total += 1
            lng_raw = row.get("lng", "").strip()
            lat_raw = row.get("lat", "").strip()

            if lng_raw and lat_raw:
                try:
                    lng = float(lng_raw)
                    lat = float(lat_raw)
                    name = row.get("景点", "").strip()
                    if name:
                        geo_index[name] = {"lng": lng, "lat": lat}
                        success += 1
                except ValueError:
                    pass

    # 保存 JSON
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(geo_index, f, ensure_ascii=False, indent=2)

    print(f"经纬度索引构建完成!")
    print(f"  CSV 总记录: {total}")
    print(f"  成功匹配: {success}")
    print(f"  输出文件: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
