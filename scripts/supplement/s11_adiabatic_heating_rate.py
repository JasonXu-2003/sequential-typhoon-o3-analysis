import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from netCDF4 import Dataset
from wrf import getvar, interplevel, to_np, latlon_coords

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure
from validation_plot_utils import finalize_validation_layout, set_validation_date_axis

# ================= 配置区域 =================
# 1. 输入和输出路径
input_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_supplement_root"] / "subsidence_heating"))
apply_manuscript_style()

# 2. 目标气压层 (700hPa 是下沉增温最显著的层)
target_pressure = 700.0  # hPa

# 3. 定义珠三角 (GBA) 的经纬度范围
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

    time_len = len(ncfile.dimensions['Time'])
    print(f"Total time steps: {time_len}")

    times_list = []
    heating_rate_list = []

    print("Calculating Adiabatic Heating Rate...")

    for t in range(time_len):
        if t % 10 == 0:
            print(f"Processing step {t}/{time_len}...")

        # 1. 读取变量 (W, Theta, Height, Pressure)
        # wa: 垂直风速 (m/s)
        # th: 位温 (Potential Temperature, K)
        # z:  位势高度 (Geopotential Height, m)
        # p:  气压 (Pressure, hPa)
        wa = getvar(ncfile, "wa", timeidx=t)
        th = getvar(ncfile, "th", timeidx=t)
        z = getvar(ncfile, "z", timeidx=t)
        p = getvar(ncfile, "pressure", timeidx=t)

        # 第一次循环时获取经纬度Mask
        if t == 0:
            lats, lons = latlon_coords(wa)
            lats = to_np(lats)
            lons = to_np(lons)
            region_mask = (lats >= lat_min) & (lats <= lat_max) & \
                          (lons >= lon_min) & (lons <= lon_max)
            print(f"GBA Region Grid Points: {np.sum(region_mask)}")

        # 2. 计算垂直梯度 d(theta)/dz
        # 使用 numpy.gradient 计算垂直方向 (axis=0) 的梯度
        # 注意：z 是 3D 数组，不能直接用 scalar 步长，我们需要手动计算

        # 简单差分法：
        # d_th = th(k+1) - th(k-1)
        # d_z  = z(k+1) - z(k-1)
        # 但为了保持数组形状一致方便插值，我们使用 np.gradient
        # 这里的梯度单位是 K/grid_point，需要除以 dz (m/grid_point) 转换为 K/m

        th_np = to_np(th)
        z_np = to_np(z)
        wa_np = to_np(wa)

        # 计算每一层的垂直梯度 (K/m)
        # d_theta / d_index
        grad_th = np.gradient(th_np, axis=0)
        # d_z / d_index
        grad_z = np.gradient(z_np, axis=0)

        # 避免除以0 (虽然高度差不可能为0)
        grad_z[grad_z == 0] = 1e-6

        # d_theta / d_z (K/m)
        dth_dz = grad_th / grad_z

        # 3. 计算绝热增温率 (Adiabatic Heating Rate)
        # Formula: Heat_Rate = -W * (d_theta / d_z)
        # 单位: (m/s) * (K/m) = K/s
        heat_rate_k_s = -wa_np * dth_dz

        # 转换为更直观的单位: K/day (度/天)
        # 1 day = 86400 seconds
        heat_rate_k_day = heat_rate_k_s * 86400.0

        # 4. 插值到 700 hPa
        # 我们需要先把 heat_rate_k_day 变回 xarray 或直接插值 numpy array (wrf-python支持)
        hr_700 = interplevel(heat_rate_k_day, p, target_pressure)
        hr_700_np = to_np(hr_700)

        # 5. 区域平均
        hr_gba = hr_700_np[region_mask]
        hr_mean = np.nanmean(hr_gba)

        times_list.append(to_np(wa.Time))
        heating_rate_list.append(hr_mean)

    # ================= 绘图 =================
    print("Plotting...")
    fig, ax = plt.subplots(figsize=(9, 4.5))

    # 绘制主线
    ax.plot(
        times_list,
        heating_rate_list,
        color='darkorange',
        linewidth=2,
        label=f'Heating Rate @ {int(target_pressure)}hPa'
    )

    # 添加 0 线
    ax.axhline(0, color='black', linestyle='--', linewidth=1)

    # 填充正值区域 (增温效应) - 你的核心证据
    ax.fill_between(
        times_list,
        heating_rate_list,
        0,
        where=(np.array(heating_rate_list) > 0),
        color='red',
        alpha=0.3,
        label='Adiabatic Warming',
    )

    # 格式化
    ax.set_ylabel('Adiabatic Heating Rate (K/day)', fontsize=14)
    ax.set_title(
        f'Time Series of Subsidence Heating Rate over GBA ({int(target_pressure)} hPa)',
        fontsize=14,
        fontweight='bold',
        pad=12,
    )
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.25)
    set_validation_date_axis(ax, times_list, xlabel="Time (UTC)")
    finalize_validation_layout(fig, kind="timeseries")

    save_filename = os.path.join(output_dir, "GBA_HeatingRate_TimeSeries.png")
    png_path, pdf_path = save_figure(fig, save_filename, dpi=300, tight=False)
    print(f"Success! Figure saved to: {png_path}")
    print(f"Success! Figure saved to: {pdf_path}")


if __name__ == "__main__":
    main()
