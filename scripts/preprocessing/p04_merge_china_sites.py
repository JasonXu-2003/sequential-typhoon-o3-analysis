#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
功能说明
--------
将目录中的多个 china_sites_YYYYMMDD.csv 文件：

1）按时间拼接成一个“长表”：
   datetime | station | type | value

2）整理成“宽表时序数据”：
   datetime | station | PM2.5 | PM10 | O3 | NO2 | ...

3）按站点分别输出，每个站点一个完整时序文件

适用数据格式（你提供的格式）：
--------------------------------
列名包括：
date, hour, type, <站点1>, <站点2>, <站点3>, ...

date : YYYYMMDD
hour : 0–23
type : 污染物或指标名称（PM2.5, O3, NO2_24h 等）
"""

import os
import glob
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir

# ==============================
# 1. 路径设置（已按你的要求写死）
# ==============================

# 输入数据目录（存放 china_sites_YYYYMMDD.csv）
INPUT_DIR = str(PATHS["obs_china_input_dir"])

# 输出数据目录
OUTPUT_DIR = str(ensure_dir(PATHS["data_derived_root"]))

# 如果输出目录不存在，则创建
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# 2. 读取单个日期文件并转为“长表”
# ==============================

def read_one_file(filepath):
    """
    读取单个 china_sites_YYYYMMDD.csv 文件
    转换为长表格式：datetime, station, type, value
    """
    df = pd.read_csv(filepath)

    # 将 date + hour 合并为 datetime
    df["date"] = df["date"].astype(str)
    df["hour"] = df["hour"].astype(int)
    df["datetime"] = (
        pd.to_datetime(df["date"], format="%Y%m%d")
        + pd.to_timedelta(df["hour"], unit="h")
    )

    # 找出站点列（除去元数据列）
    meta_cols = ["date", "hour", "type", "datetime"]
    station_cols = [c for c in df.columns if c not in meta_cols]

    # 宽表 → 长表
    long_df = df.melt(
        id_vars=["datetime", "type"],
        value_vars=station_cols,
        var_name="station",
        value_name="value"
    )

    return long_df[["datetime", "station", "type", "value"]]

# ==============================
# 3. 批量读取并拼接所有日期
# ==============================

files = sorted(glob.glob(os.path.join(INPUT_DIR, "china_sites_*.csv")))

if not files:
    raise RuntimeError("未在输入目录中找到 china_sites_*.csv 文件")

print(f"共发现 {len(files)} 个日期文件，开始合并...")

long_list = []
for f in files:
    print("读取：", os.path.basename(f))
    long_list.append(read_one_file(f))

# 合并为一个大长表
long_all = pd.concat(long_list, ignore_index=True)

# 去除重复（防止日期文件有重叠）
long_all = long_all.drop_duplicates(
    subset=["datetime", "station", "type"],
    keep="last"
)

# 排序，方便后续使用
long_all = long_all.sort_values(
    ["station", "datetime", "type"]
).reset_index(drop=True)

# ==============================
# 4. 输出目标 ①：总长表
# ==============================

long_path = os.path.join(
    OUTPUT_DIR,
    "all_days_timeseries_long.csv"
)

long_all.to_csv(long_path, index=False, encoding="utf-8-sig")
print("已输出：", long_path)

# ==============================
# 5. 输出目标 ②：站点 × 污染物宽表时序
# ==============================

wide_df = (
    long_all
    .pivot_table(
        index=["datetime", "station"],
        columns="type",
        values="value",
        aggfunc="mean"
    )
    .reset_index()
    .sort_values(["station", "datetime"])
)

wide_path = os.path.join(
    OUTPUT_DIR,
    "all_days_station_timeseries_wide.csv"
)

wide_df.to_csv(wide_path, index=False, encoding="utf-8-sig")
print("已输出：", wide_path)

# ==============================
# 6. 输出目标 ③：每个站点一个文件
# ==============================

per_station_dir = os.path.join(OUTPUT_DIR, "PRD_per_station_20250101-20251206")
os.makedirs(per_station_dir, exist_ok=True)

for station, g in wide_df.groupby("station"):
    station_file = os.path.join(
        per_station_dir,
        f"{station}_timeseries.csv"
    )
    g.to_csv(station_file, index=False, encoding="utf-8-sig")

print("已输出每站点时序文件到：", per_station_dir)
print("全部处理完成。")
