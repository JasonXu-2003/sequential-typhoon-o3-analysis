from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from netCDF4 import Dataset
from wrf import (getvar, to_np, vertcross, CoordPair,
                 get_cartopy, latlon_coords, extract_times)
import pandas as pd
import math

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure

# ================= 配置区域 =================
wrf_file_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_supplement_root"] / "vertical_cross_projected")) + "/"
apply_manuscript_style()

# 设定目标时间 污染最严重 (2025-09-22 14:00 LST = 06:00 UTC)
target_date_str = "2025-09-22 06:00"

# 剖面路径：从东南(HK) 到 西北(GZ)
# start_point 会显示在图的左侧 (x=0)
# end_point 会显示在图的右侧
start_point = CoordPair(lat=21.8, lon=114.2)  # 近海/香港东南
end_point = CoordPair(lat=23.3, lon=113.1)  # 广州/佛山北部

# 绘图高度限制
plot_max_height = 4000
ozone_cmap = "RdBu_r"


# ===========================================

def plot_vertical_cross_section(ncfile, time_idx):
    print(f"正在处理第 {time_idx} 帧的数据...")

    # 1. 读取变量
    z = getvar(ncfile, "z", timeidx=time_idx)
    o3 = getvar(ncfile, "o3", timeidx=time_idx)
    ua = getvar(ncfile, "ua", timeidx=time_idx)  # U (West-East)
    va = getvar(ncfile, "va", timeidx=time_idx)  # V (South-North)
    wa = getvar(ncfile, "wa", timeidx=time_idx)  # W (Vertical)

    # 辅助变量用于单位换算
    P = getvar(ncfile, "P", timeidx=time_idx)
    PB = getvar(ncfile, "PB", timeidx=time_idx)
    T = getvar(ncfile, "T", timeidx=time_idx)

    # ppmv -> ug/m3 转换
    full_p = P + PB
    full_t = (T + 300) * ((full_p / 100000.0) ** 0.2854)
    o3_ugm3 = o3 * (48.00 * full_p) / (8.314 * full_t)

    # 2. 进行垂直插值 (Vertcross)
    print("正在进行垂直插值...")
    o3_cross = vertcross(o3_ugm3, z, wrfin=ncfile,
                         start_point=start_point, end_point=end_point,
                         latlon=True, meta=True)

    u_cross = vertcross(ua, z, wrfin=ncfile, start_point=start_point, end_point=end_point, latlon=True)
    v_cross = vertcross(va, z, wrfin=ncfile, start_point=start_point, end_point=end_point, latlon=True)
    w_cross = vertcross(wa, z, wrfin=ncfile, start_point=start_point, end_point=end_point, latlon=True)

    # 3. 计算切向投影风 (Projected Wind)
    # 计算剖面线的角度 (相对于正东)
    lat1, lon1 = start_point.lat, start_point.lon
    lat2, lon2 = end_point.lat, end_point.lon

    # 将经度差转换为近似距离比例 (简单的球体投影修正)
    dx = (lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    dy = lat2 - lat1

    # 计算剖面线的旋转角度 (弧度)
    cut_angle = np.arctan2(dy, dx)

    # 投影公式: U_proj = u*cos(theta) + v*sin(theta)
    u_val = to_np(u_cross)
    v_val = to_np(v_cross)
    w_val = to_np(w_cross)

    # projected_wind > 0: 风从 Start(左) 吹向 End(右)
    # projected_wind < 0: 风从 End(右) 吹向 Start(左)
    projected_wind = u_val * np.cos(cut_angle) + v_val * np.sin(cut_angle)

    # 4. 开始绘图
    fig, ax = plt.subplots(figsize=(12, 6))

    # 获取坐标用于X轴标签
    coord_pairs = to_np(o3_cross.coords["xy_loc"])
    x_lats = [pair.lat for pair in coord_pairs]
    x_lons = [pair.lon for pair in coord_pairs]

    # 构建网格
    xs = np.arange(o3_cross.shape[1])
    ys = to_np(o3_cross.coords["vertical"])

    # 填色 (Contourf)
    if plot_max_height > 10000:
        levels = np.arange(0, 200, 10)
    else:
        levels = np.arange(0, 240, 10)  # 针对污染加大了上限

    mesh = ax.contourf(xs, ys, to_np(o3_cross), levels=levels,
                       cmap=ozone_cmap, extend='both')

    # 5. 画风场矢量 (Quiver) - 修正为等长箭头

    # --- 归一化处理开始 ---
    # 我们不仅要归一化物理风速，还要考虑画图时的视觉比例 (w_scale)
    # 否则垂直风(w)远小于水平风(u)，归一化后垂直分量会消失

    w_scale = 50  # 保持之前的放大倍数

    # 构造用于画图的 U 和 V 分量
    u_plot = projected_wind
    w_plot = w_val * w_scale

    # 计算合成矢量的模 (Magnitude)
    # 加上 1e-6 是为了防止除以 0
    magnitude = np.sqrt(u_plot ** 2 + w_plot ** 2) + 1e-6

    # 归一化：让所有箭头的长度都变成 1
    u_norm = u_plot / magnitude
    w_norm = w_plot / magnitude
    # --- 归一化处理结束 ---

    skip = 3  # 抽稀步长

    # 使用 u_norm 和 w_norm 画图
    # scale 参数含义变了：
    # 之前 scale=400 是对应 m/s 的数值
    # 现在输入是单位向量(长度为1)，scale 控制的是箭头的“视觉密度/大小”
    # scale 越小，箭头看起来越长

    Q = ax.quiver(xs[::skip], ys[::skip],
                  u_norm[::skip, ::skip],
                  w_norm[::skip, ::skip],
                  scale=30,  # 调整这个数值来改变箭头长短 (建议 20-30)
                  width=0.003,  # 箭头杆的粗细
                  headwidth=3.5,  # 箭头头部宽度
                  headlength=4,  # 箭头头部长度
                  color='black',
                  alpha=0.6,
                  pivot='mid')  # 让箭头中心对准网格点，旋转时视觉更准
    # 6. 坐标轴与标签设置
    # 设置X轴刻度
    x_indices = np.linspace(0, len(xs) - 1, 6, dtype=int)
    x_labels = [f"{x_lats[i]:.2f}N\n{x_lons[i]:.2f}E" for i in x_indices]
    ax.set_xticks(x_indices)
    ax.set_xticklabels(x_labels, fontsize=9)

    # 限制高度
    ax.set_ylim(0, plot_max_height)

    # 标注城市 (近似位置)
    city_lats = {"HK": 22.3, "SZ": 22.5, "GZ": 23.1}
    for city, lat in city_lats.items():
        # 在 lat 列表中找最近的点
        idx = (np.abs(np.array(x_lats) - lat)).argmin()
        ax.axvline(x=idx, color='gray', linestyle=':', alpha=0.5)
        ax.text(idx, plot_max_height * 0.96, city, ha='center', fontweight='bold', color='black')

    # 标注方向
    ax.text(0, -plot_max_height * 0.12, "South-East (Start)", ha='left', fontsize=10, color='blue')
    ax.text(len(xs) - 1, -plot_max_height * 0.12, "North-West (End)", ha='right', fontsize=10, color='blue')

    ax.set_ylabel("Height (m)", fontsize=12)
    ax.set_xlabel("Location Coordinates", fontsize=12)
    ax.set_title(f"Vertical Cross Section (Projected Wind & O3)\nTime: {target_date_str} UTC", fontsize=14)

    # Colorbar
    cbar = plt.colorbar(mesh, ax=ax)
    cbar.set_label("O3 ($\\mu g/m^3$)", fontsize=12)

    # 保存图片
    save_name = f"{output_dir}Fig4_VertCross_ProjectedWind_H{plot_max_height}.png"
    png_path, pdf_path = save_figure(fig, save_name, dpi=300)
    print(f"图片已保存: {png_path}")
    print(f"图片已保存: {pdf_path}")


# 执行主程序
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
