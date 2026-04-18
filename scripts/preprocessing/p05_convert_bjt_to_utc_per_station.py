#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
功能说明
--------
1. 读取 PRD_per_station 目录下的 CSV 文件。
2. 【筛选】：仅处理指定的站点（基于你提供的图片列表）。
3. 【转换】：将时间从 北京时间 (UTC+8) 转为 世界时 (UTC)，即减去 8 小时。
4. 【重命名】：输出文件命名格式为 "站点编号_城市拼音_timeseries.csv"。
5. 输出到 PRD_per_station_UTC 目录。
"""

import os
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir

# ==============================
# 1. 基础配置
# ==============================

INPUT_DIR = str(PATHS["obs_prd_local_dir"])

OUTPUT_DIR = str(ensure_dir(PATHS["data_derived_root"] / "PRD_per_station_20250101-20251206_UTC"))

# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# 2. 城市名中文到拼音的映射
# ==============================
CITY_PINYIN_MAP = {
    "广州": "guangzhou",
    "深圳": "shenzhen",
    "珠海": "zhuhai",
    "佛山": "foshan",
    "中山": "zhongshan",
    "江门": "jiangmen",
    "东莞": "dongguan",
    "惠州": "huizhou",
    "肇庆": "zhaoqing"
}

# ==============================
# 3. 站点清单与城市归属（基于提供的图片整理）
# Key: 站点编号, Value: 中文城市名
# ==============================
STATION_MAPPING = {
    # 广州
    "1345A": "广州", "1346A": "广州", "1347A": "广州", "1348A": "广州", "1349A": "广州",
    "1350A": "广州", "1351A": "广州", "1352A": "广州", "1353A": "广州", "1354A": "广州",
    "1355A": "广州", "2846A": "广州", "3298A": "广州", "3299A": "广州", "3300A": "广州",
    "3301A": "广州", "3302A": "广州", "3303A": "广州", "3304A": "广州", "3443A": "广州",
    "3444A": "广州", "3445A": "广州", "3446A": "广州",

    # 深圳
    "1356A": "深圳", "1357A": "深圳", "1358A": "深圳", "1359A": "深圳", "1360A": "深圳",
    "1361A": "深圳", "1362A": "深圳", "1363A": "深圳", "1364A": "深圳", "1365A": "深圳",
    "1366A": "深圳", "3305A": "深圳", "3306A": "深圳", "3307A": "深圳", "3447A": "深圳",
    "3623A": "深圳",

    # 珠海
    "1367A": "珠海", "1368A": "珠海", "1369A": "珠海", "1370A": "珠海", "3308A": "珠海",
    "3448A": "珠海",

    # 佛山
    "1371A": "佛山", "1372A": "佛山", "1373A": "佛山", "1374A": "佛山", "1375A": "佛山",
    "1376A": "佛山", "1377A": "佛山", "1378A": "佛山", "3625A": "佛山",

    # 中山
    "1379A": "中山", "1380A": "中山", "1381A": "中山", "1382A": "中山", "3454A": "中山",

    # 江门
    "1383A": "江门", "1384A": "江门", "1385A": "江门", "1386A": "江门", "3311A": "江门",
    "3449A": "江门",

    # 东莞
    "1387A": "东莞", "1388A": "东莞", "1389A": "东莞", "1390A": "东莞", "1391A": "东莞",
    "3319A": "东莞", "3626A": "东莞", "3627A": "东莞",

    # 惠州
    "1392A": "惠州", "1393A": "惠州", "1394A": "惠州", "1395A": "惠州", "1396A": "惠州",
    "3314A": "惠州", "3452A": "惠州",

    # 肇庆
    "1397A": "肇庆", "1398A": "肇庆", "1399A": "肇庆", "1400A": "肇庆", "3313A": "肇庆",
    "3451A": "肇庆"
}

# ==============================
# 4. 主处理逻辑
# ==============================

print(f"目标处理站点数：{len(STATION_MAPPING)} 个")
print(f"输入目录：{INPUT_DIR}")
print(f"输出目录：{OUTPUT_DIR}")
print("-" * 50)

success_count = 0
skip_count = 0

for station_id, city_cn in STATION_MAPPING.items():
    # 构造原始文件名（假设前一步生成的格式是 站点ID_timeseries.csv）
    # 注意：如果你的原始文件包含中文名或其他后缀，这里需要相应调整
    # 根据上文，原始文件名为 f"{station}_timeseries.csv"
    input_filename = f"{station_id}_timeseries.csv"
    input_path = os.path.join(INPUT_DIR, input_filename)

    # 检查文件是否存在
    if not os.path.exists(input_path):
        print(f"[跳过] 未找到文件：{input_filename}")
        skip_count += 1
        continue

    # 读取数据
    try:
        df = pd.read_csv(input_path)

        # 确保 datetime 列存在
        if "datetime" not in df.columns:
            print(f"[错误] {input_filename} 缺少 datetime 列")
            continue

        # 1. 转换时间格式
        df["datetime"] = pd.to_datetime(df["datetime"])

        # 2. 北京时间 UTC+8 -> 世界时 UTC+0 (减8小时)
        df["datetime"] = df["datetime"] - pd.to_timedelta(8, unit="h")

        # 3. 构造新文件名：编号_城市拼音_timeseries.csv
        city_pinyin = CITY_PINYIN_MAP.get(city_cn, "unknown")
        new_filename = f"{station_id}_{city_pinyin}_timeseries.csv"
        output_path = os.path.join(OUTPUT_DIR, new_filename)

        # 4. 输出
        df.to_csv(output_path, index=False, encoding="utf-8-sig")

        # 简单进度提示
        # print(f"[处理完成] {input_filename} -> {new_filename}")
        success_count += 1

    except Exception as e:
        print(f"[异常] 处理 {input_filename} 时出错: {e}")

print("-" * 50)
print(f"处理结束。")
print(f"成功转换: {success_count} 个")
print(f"未找到源文件: {skip_count} 个")
print(f"结果已保存至: {OUTPUT_DIR}")
