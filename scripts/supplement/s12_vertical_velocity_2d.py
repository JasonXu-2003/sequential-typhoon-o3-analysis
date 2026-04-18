import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from netCDF4 import Dataset
from wrf import getvar, interplevel, to_np, latlon_coords, ALL_TIMES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure

# ================= 配置部分 =================
# 输入文件路径 (请确认路径是否完全正确)
input_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_supplement_root"] / "w_speed_2d"))
apply_manuscript_style()

# 目标时间 (UTC) - 对应论文中的 Peak Pollution 时刻
# 格式必须严格匹配 WRF 输出格式 (YYYY-MM-DD_HH:MM:SS)
target_time_str = "2025-09-22_06:00:00"

# 目标气压层
target_pressure = 700.0  # hPa

# 绘图范围 (珠三角放大视图)
extent = [112.5, 115.5, 21.5, 23.5]  # [Lon_min, Lon_max, Lat_min, Lat_max]

# 核心城市坐标 (用来做参照物)
cities = {
    'Guangzhou': (113.26, 23.13),
    'Foshan': (113.12, 23.02),
    'Dongguan': (113.75, 23.02),
    'Shenzhen': (114.05, 22.54),
    'Hong Kong': (114.17, 22.32),
    'Zhuhai': (113.57, 22.27),
    'Macau': (113.54, 22.19)
}


# ===========================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def main():
    print(f"Opening WRF file: {input_path}")
    ensure_dir(output_dir)

    try:
        ncfile = Dataset(input_path)
    except FileNotFoundError:
        print("Error: 文件未找到，请检查路径。")
        return

    # 1. 自动寻找目标时间索引
    print("Searching for target time index...")
    # 获取所有时间字符串
    times_var = getvar(ncfile, "times", timeidx=ALL_TIMES)
    # 将 xarray/numpy 的字节串转换为普通字符串
    times_strings = [str(t.values) for t in times_var]

    # 简单的格式清洗 (去掉 'T' 和纳秒部分，匹配 wrfout 格式)
    # wrf-python 返回的通常是 numpy.datetime64，转 string 后像 '2025-09-22T06:00:00.000000000'
    # 我们需要模糊匹配
    try:
        # 寻找包含 target_time_str (如 "2025-09-22_06" 或类似) 的索引
        # 先把目标时间转成类似格式 "2025-09-22T06" 以便匹配
        match_str = target_time_str.replace("_", "T")[:13]  # 取到小时

        time_idx = -1
        for idx, t_str in enumerate(times_strings):
            if match_str in t_str:
                time_idx = idx
                break

        if time_idx == -1:
            print(f"Warning: Exact time {target_time_str} not found in file.")
            print(f"Available range: {times_strings[0]} to {times_strings[-1]}")
            return

        print(f"Found time index: {time_idx} corresponding to {times_strings[time_idx]}")

    except Exception as e:
        print(f"Error processing time: {e}")
        return

    # 2. 读取变量 (W 和 Pressure)
    print("Reading W and Pressure...")
    # wa 是垂直风速 (destaggered to mass points), 单位 m/s
    wa = getvar(ncfile, "wa", timeidx=time_idx)
    p = getvar(ncfile, "pressure", timeidx=time_idx)

    # 3. 垂直插值到 700 hPa
    print(f"Interpolating to {target_pressure} hPa...")
    w_700 = interplevel(wa, p, target_pressure)

    # 4. 开始绘图
    print("Plotting map...")

    # 获取经纬度
    lats, lons = latlon_coords(w_700)

    # 创建画布
    fig = plt.figure(figsize=(12, 10))
    ax = plt.axes(projection=ccrs.PlateCarree())

    # 转换单位 m/s -> cm/s
    w_vals = to_np(w_700) * 100.0

    # 设置色标范围
    # 重点：为了看清下沉，我们把范围设在 -10 到 10 cm/s
    # 蓝色 = 下沉 (Negative)，红色 = 上升 (Positive)
    levels = np.linspace(-10, 10, 21)

    # 绘制填色图 (Contourf)
    # cmap="RdBu_r": Red-Blue-Reversed.
    # 原版 RdBu: Red(正)-Blue(负).
    # 我们想要: Blue(下沉/负) - Red(上升/正).
    # 所以如果不加 _r, Blue是正. 加了 _r, Blue 是正? 等等，check一下.
    # 标准气象习惯：冷色(蓝)代表下沉/冷? 不一定.
    # 这里我们显式定义:
    # RdBu: Red(low/negative) -> Blue(high/positive).
    # RdBu_r: Blue(low/negative) -> Red(high/positive).
    # 我们希望 W<0 (下沉) 是蓝色. 所以用 RdBu_r.

    plt.contourf(to_np(lons), to_np(lats), w_vals,
                 levels=levels,
                 cmap="RdBu_r",
                 transform=ccrs.PlateCarree(),
                 extend='both')

    # 添加色标
    cbar = plt.colorbar(shrink=0.8, pad=0.05)
    cbar.set_label('Vertical Velocity (cm/s)\n[Blue = Subsidence (W<0)]   [Red = Updraft (W>0)]', fontsize=12,
                   fontweight='bold')

    # 添加海岸线和城市边界
    ax.coastlines(resolution='10m', color='black', linewidth=1)
    # ax.add_feature(cfeature.BORDERS, linestyle=':') # 国界可能在大湾区不明显

    # 标记城市位置 (关键步骤！)
    for name, (lon, lat) in cities.items():
        # 画星号
        ax.plot(lon, lat, marker='*', color='yellow', markeredgecolor='black', markersize=12,
                transform=ccrs.PlateCarree(), zorder=10)
        # 写名字
        ax.text(lon + 0.03, lat + 0.03, name, transform=ccrs.PlateCarree(), fontsize=11, fontweight='bold',
                color='black', zorder=10)

    # 设置地图范围
    ax.set_extent(extent, crs=ccrs.PlateCarree())

    # 添加网格线
    add_outside_map_ticks(ax)

    # 标题
    plt.title(f"Vertical Wind Speed (W) @ {int(target_pressure)} hPa\nTime: {target_time_str} (UTC)", fontsize=16)

    # 保存
    save_filename = os.path.join(output_dir, "W_Spatial_Distribution_700hPa.png")
    png_path, pdf_path = save_figure(plt.gcf(), save_filename, dpi=300)
    print(f"Success! Map saved to: {png_path}")
    print(f"Success! Map saved to: {pdf_path}")


if __name__ == "__main__":
    main()
