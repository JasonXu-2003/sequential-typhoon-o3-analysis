from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from netCDF4 import Dataset
from wrf import (getvar, to_np, vertcross, CoordPair,
                 get_cartopy, latlon_coords, extract_times)
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import MANUSCRIPT_FONT_SIZE, apply_manuscript_style, save_figure


wrf_file_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_main_root"] / "vertical_cross")) + "/"
apply_manuscript_style()

# 设定目标时间 污染最严重
target_date_str = "2025-09-22 06:00"  # UTC时间 (14:00 LST)

# 香港深圳广州佛山
start_point = CoordPair(lat=21.8, lon=114.2)
end_point = CoordPair(lat=23.3, lon=113.1)

# 设为 15000 看平流层是否下沉
# 设为 4000 看边界层内的累积
plot_max_height = 4000
ozone_cmap = "RdBu_r"
target_time_lst_str = (
    pd.to_datetime(target_date_str) + pd.Timedelta(hours=8)
).strftime("%Y-%m-%d %H:%M LST")


# 画图
def plot_vertical_cross_section(ncfile, time_idx):
    print(f"正在处理第 {time_idx} 帧的数据...")

    # z: 模型层高度
    z = getvar(ncfile, "z", timeidx=time_idx)
    # o3: 臭氧
    o3 = getvar(ncfile, "o3", timeidx=time_idx)
    # 垂直风 (wa) 和 水平风 (ua, va)
    wa = getvar(ncfile, "wa", timeidx=time_idx)
    # 风场
    ua = getvar(ncfile, "ua", timeidx=time_idx)
    va = getvar(ncfile, "va", timeidx=time_idx)

    # 辅助变量用于单位换算
    P = getvar(ncfile, "P", timeidx=time_idx)
    PB = getvar(ncfile, "PB", timeidx=time_idx)
    T = getvar(ncfile, "T", timeidx=time_idx)

    # ppmv -> ug/m3
    full_p = P + PB
    full_t = (T + 300) * ((full_p / 100000.0) ** 0.2854)
    o3_ugm3 = o3 * (48.00 * full_p) / (8.314 * full_t)

    # 臭氧切片
    o3_cross = vertcross(o3_ugm3, z, wrfin=ncfile,
                         start_point=start_point, end_point=end_point,
                         latlon=True, meta=True)

    # 风场切片
    # 算切面上的水平风分量 和垂直风分量
    u_cross = vertcross(ua, z, wrfin=ncfile, start_point=start_point, end_point=end_point, latlon=True)
    v_cross = vertcross(va, z, wrfin=ncfile, start_point=start_point, end_point=end_point, latlon=True)
    w_cross = vertcross(wa, z, wrfin=ncfile, start_point=start_point, end_point=end_point, latlon=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # 获取切片后的坐标
    # vertcross 结果的 coord_pairs 是 (x, y) 索引 要转回 lat/lon
    coord_pairs = to_np(o3_cross.coords["xy_loc"])
    x_lats = [pair.lat for pair in coord_pairs]  # 提取纬度作为 X 轴
    x_lons = [pair.lon for pair in coord_pairs]

    # 构建绘图网格
    xs = np.arange(o3_cross.shape[1])
    ys = to_np(o3_cross.coords["vertical"])

    # 填色保护
    levels = np.arange(0, 211, 10)

    mesh = ax.contourf(xs, ys, to_np(o3_cross), levels=levels,
                       cmap=ozone_cmap, extend='both')

    # 风场箭头
    # 垂直风放大倍数
    w_scale = 50

    # 水平风分量
    horiz_wind = np.sqrt(to_np(u_cross) ** 2 + to_np(v_cross) ** 2)

    # 抽稀
    skip = 5
    Q = ax.quiver(xs[::skip], ys[::skip],
                  -horiz_wind[::skip, ::skip],  # 负号是为了让风看起来是从右(东南)吹向左(西北)
                  to_np(w_cross)[::skip, ::skip] * w_scale,
                  scale=400, color='black', alpha=0.6, width=0.0025, headwidth=4)

    x_indices = np.linspace(0, len(xs) - 1, 6, dtype=int)
    x_labels = [f"{x_lats[i]:.2f}N\n{x_lons[i]:.2f}E" for i in x_indices]

    ax.set_xticks(x_indices)
    ax.set_xticklabels(x_labels, fontsize=MANUSCRIPT_FONT_SIZE)

    # 限制高度
    ax.set_ylim(0, plot_max_height)

    # 标注城市
    city_lats = {"HK": 22.3, "SZ": 22.5, "GZ": 23.1}
    for city, lat in city_lats.items():
        # 找最近的索引
        idx = (np.abs(np.array(x_lats) - lat)).argmin()
        ax.axvline(x=idx, color='gray', linestyle=':', alpha=0.5)
        ax.text(idx, plot_max_height * 0.95, city, ha='center', fontweight='bold')

    ax.set_ylabel("Height (m)", fontsize=MANUSCRIPT_FONT_SIZE)
    ax.set_xlabel("Location (South-East -> North-West)", fontsize=MANUSCRIPT_FONT_SIZE)
    ax.set_title(
        f"Vertical Cross Section of O$_3$ and Wind along the GBA Axis ({target_time_lst_str})",
        fontsize=MANUSCRIPT_FONT_SIZE,
        fontweight="bold",
        pad=8,
    )

    # Colorbar
    cbar = plt.colorbar(mesh, ax=ax)
    cbar.set_label("O3 ($\\mu g/m^3$)", fontsize=MANUSCRIPT_FONT_SIZE)
    cbar.set_ticks(np.arange(0, 211, 30))

    # 保存
    save_name = f"{output_dir}Fig4_VertCross_H{plot_max_height}.png"
    png_path, pdf_path = save_figure(fig, save_name, dpi=300)
    print(f"图片已保存: {png_path}")
    print(f"图片已保存: {pdf_path}")


# 执行
if __name__ == "__main__":
    try:
        ncfile = Dataset(wrf_file_path)

        # 时间匹配
        times = extract_times(ncfile, timeidx=None, method="cat")
        times_pd = pd.to_datetime(times)
        target_time = pd.to_datetime(target_date_str)

        # 查找索引
        if target_time in times_pd:
            time_idx = np.where(times_pd == target_time)[0][0]
            print(f"找到目标时间索引: {time_idx}")
            plot_vertical_cross_section(ncfile, time_idx)
        else:
            print(f"警告: 未找到确切时间 {target_date_str}，将使用最后一帧测试。")
            plot_vertical_cross_section(ncfile, -1)

    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"发生错误: {e}")
