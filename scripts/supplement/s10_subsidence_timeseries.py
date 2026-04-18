import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, interplevel, to_np, latlon_coords, ALL_TIMES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure
from validation_plot_utils import finalize_validation_layout, set_validation_date_axis

# ================= 配置区域 =================
# 1. 输入和输出路径
input_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_supplement_root"] / "subsidence"))
apply_manuscript_style()

# 2. 目标气压层 (通常 700hPa 或 500hPa 是下沉运动最显著的层)
target_pressure = 700.0  # hPa

# 3. 定义珠三角 (GBA) 的经纬度范围 (根据你的研究区域调整)
# 这里的范围覆盖了 广州、深圳、珠海、香港 等核心区
lat_min, lat_max = 21.8, 23.5
lon_min, lon_max = 112.5, 115.5


# ===========================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def main():
    print(f"Reading WRF file: {input_path}")
    ensure_dir(output_dir)

    try:
        ncfile = Dataset(input_path)
    except FileNotFoundError:
        print("Error: 文件未找到，请检查路径。")
        return

    # 获取时间序列长度
    time_len = len(ncfile.dimensions['Time'])
    print(f"Total time steps: {time_len}")

    # 初始化列表存储结果
    times_list = []
    w_avg_list = []

    print("Processing time steps (this may take a while)...")

    # 循环处理每个时间步 (为了节省内存，逐个读取)
    for t in range(time_len):
        if t % 10 == 0:
            print(f"Processing step {t}/{time_len}...")

        # 1. 读取变量
        # wa: 垂直风速 (W component of wind on mass points), 单位 m/s
        # p:  气压 (Pressure), 单位 hPa/Pa (getvar自动处理单位)
        # wrf-python 的 getvar('wa') 会自动把 W 从交错网格(stag)插值到质量网格(mass)
        wa = getvar(ncfile, "wa", timeidx=t)
        p = getvar(ncfile, "pressure", timeidx=t)

        # 获取经纬度 (只需第一次获取)
        if t == 0:
            lats, lons = latlon_coords(wa)
            lats = to_np(lats)
            lons = to_np(lons)

            # 创建区域掩码 (Mask)
            # 找到在 lat_min/max 和 lon_min/max 范围内的网格点
            region_mask = (lats >= lat_min) & (lats <= lat_max) & \
                          (lons >= lon_min) & (lons <= lon_max)

            points_count = np.sum(region_mask)
            print(f"GBA Region Grid Points: {points_count}")
            if points_count == 0:
                print("Error: 选定区域内没有网格点，请检查经纬度范围。")
                return

        # 2. 垂直插值：将 W 插值到 700 hPa
        # W_level 形状: (lat, lon)
        w_level = interplevel(wa, p, target_pressure)
        w_level_np = to_np(w_level)

        # 3. 区域平均
        # 只提取 mask 为 True 的区域
        w_gba = w_level_np[region_mask]

        # 计算平均值 (这里单位是 m/s，为了看下沉，通常转换为 cm/s 更直观)
        w_mean_cms = np.nanmean(w_gba) * 100.0

        # 记录时间
        # getvar 获取的 xarray 对象包含时间信息
        times_list.append(to_np(wa.Time))
        w_avg_list.append(w_mean_cms)

    # ================= 绘图部分 =================
    print("Plotting...")

    fig, ax = plt.subplots(figsize=(9, 4.5))

    # 绘制线条
    ax.plot(times_list, w_avg_list, color='blue', linewidth=2, label=f'GBA Mean W @ {int(target_pressure)}hPa')

    # 添加 0 线 (区分上升/下沉)
    ax.axhline(0, color='black', linestyle='--', linewidth=1)

    # 填充下沉区域 (负值区域) - 你的论文核心证据！
    ax.fill_between(
        times_list,
        w_avg_list,
        0,
        where=(np.array(w_avg_list) < 0),
        color='red',
        alpha=0.3,
        label='Subsidence (Downdraft)',
    )

    # 格式化时间轴
    # 标签和标题
    ax.set_ylabel('Vertical Velocity (cm/s)', fontsize=14)
    ax.set_title(
        f'Time Series of Vertical Wind Speed over GBA ({int(target_pressure)} hPa)',
        fontsize=14,
        fontweight='bold',
        pad=12,
    )
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.25)
    set_validation_date_axis(ax, times_list, xlabel="Time (UTC)")
    finalize_validation_layout(fig, kind="timeseries")

    # 保存图片
    save_filename = os.path.join(output_dir, "GBA_W_TimeSeries_700hPa.png")
    png_path, pdf_path = save_figure(fig, save_filename, dpi=300, tight=False)
    print(f"Success! Figure saved to: {png_path}")
    print(f"Success! Figure saved to: {pdf_path}")


if __name__ == "__main__":
    main()
