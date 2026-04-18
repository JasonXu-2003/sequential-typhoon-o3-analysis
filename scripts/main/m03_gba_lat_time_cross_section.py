from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from netCDF4 import Dataset
from wrf import getvar, extract_times, latlon_coords, to_np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import MANUSCRIPT_FONT_SIZE, apply_manuscript_style, save_figure


wrf_file_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_main_root"] / "dynamic_transport")) + "/"
apply_manuscript_style()

# 113.0 (佛山/江门) --- 114.6 (深圳/香港/惠州边界)
target_lon_min = 113.0
target_lon_max = 114.6
ozone_cmap = "RdBu_r"


# 数据处理
def calculate_hovmoller_data(ncfile):
    print(f"正在读取并计算 GBA 核心区 ({target_lon_min}-{target_lon_max}E) 数据...")

    times = extract_times(ncfile, timeidx=None, method="cat")
    times_pd = pd.to_datetime(times)

    t2_sample = getvar(ncfile, "T2", timeidx=0)
    lats, lons = latlon_coords(t2_sample)
    lats, lons = to_np(lats), to_np(lons)

    o3_all = getvar(ncfile, "o3", timeidx=None)
    if o3_all.ndim == 4:
        o3_surf = o3_all[:, 0, :, :]
    else:
        o3_surf = o3_all

    P = getvar(ncfile, "P", timeidx=None)
    PB = getvar(ncfile, "PB", timeidx=None)
    T = getvar(ncfile, "T", timeidx=None)

    if P.ndim == 4: P = P[:, 0, :, :]
    if PB.ndim == 4: PB = PB[:, 0, :, :]
    if T.ndim == 4: T = T[:, 0, :, :]

    full_p = P + PB
    full_t = (T + 300) * ((full_p / 100000.0) ** 0.2854)
    o3_ugm3 = to_np(o3_surf * (48.00 * full_p) / (8.314 * full_t))

    n_time = o3_ugm3.shape[0]
    n_lat = o3_ugm3.shape[1]

    hov_data = np.zeros((n_time, n_lat))
    mid_lon_idx = lons.shape[1] // 2
    lat_axis = lats[:, mid_lon_idx]

    # 计算经度平均
    for t in range(n_time):
        for j in range(n_lat):
            row_lons = lons[j, :]
            row_data = o3_ugm3[t, j, :]
            mask = (row_lons >= target_lon_min) & (row_lons <= target_lon_max)

            if np.any(mask):
                hov_data[t, j] = np.mean(row_data[mask])
            else:
                hov_data[t, j] = np.nan

    return times_pd, lat_axis, hov_data


# 画图
def plot_hovmoller(times, lats, data):
    fig, ax = plt.subplots(figsize=(10, 6))  # 稍微加宽一点

    time_nums = mdates.date2num(times)
    X, Y = np.meshgrid(time_nums, lats)

    # Lat 范围 只展示珠三角及其上游
    mesh = ax.pcolormesh(X, Y, data.T, cmap=ozone_cmap, shading='auto',
                         vmin=0, vmax=240)

    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))

    ax.set_ylabel("Latitude (°N)", fontsize=MANUSCRIPT_FONT_SIZE)
    ax.set_xlabel("Date (LST)", fontsize=MANUSCRIPT_FONT_SIZE)
    ax.set_title(
        f"Latitude-Time Hovmoller of Surface O$_3$ across the GBA Core ({target_lon_min:.1f}-{target_lon_max:.1f}°E, LST)",
        fontsize=MANUSCRIPT_FONT_SIZE,
        fontweight='bold',
        pad=8,
    )

    # 城市标注 ---
    cities = {
        "GZ/Foshan": 23.1,
        "Dongguan": 22.9,
        "Shenzhen": 22.54,
        "HK": 22.31,
        "Macau": 22.19
    }

    lat_min, lat_max = np.min(lats), np.max(lats)

    for city, lat in cities.items():
        if lat_min <= lat <= lat_max:
            ax.axhline(y=lat, color='black', linestyle='--', alpha=0.3, linewidth=1)
            ax.text(
                time_nums[0],
                lat + 0.02,
                city,
                fontsize=8,
                color='black',
                fontweight='bold',
            )

    # 限制 Y 轴显示范围

    cbar = plt.colorbar(mesh, ax=ax, pad=0.02)
    cbar.set_label("Surface O3 ($\\mu g/m^3$)", fontsize=MANUSCRIPT_FONT_SIZE)

    save_path = output_dir + "Fig1c_Hovmoller_GBA_Core.png"
    png_path, pdf_path = save_figure(fig, save_path, dpi=300)
    print(f"GBA Hovmöller 已保存: {png_path}")
    print(f"GBA Hovmöller 已保存: {pdf_path}")


#  执行
if __name__ == "__main__":
    try:
        ncfile = Dataset(wrf_file_path)
        times, lats, hov_data = calculate_hovmoller_data(ncfile)
        plot_hovmoller(times, lats, hov_data)
    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"报错: {e}")
