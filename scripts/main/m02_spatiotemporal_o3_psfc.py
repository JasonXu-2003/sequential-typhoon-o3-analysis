from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
from netCDF4 import Dataset
from wrf import (getvar, interplevel, to_np, get_cartopy, latlon_coords,
                 extract_times, cartopy_xlim, cartopy_ylim)
import cartopy.crs as ccrs
import cartopy.feature as cfeature

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure


wrf_file_path = str(PATHS["wrf_d02_file"])
output_dir = str(ensure_dir(PATHS["results_main_root"] / "synoptic_evolution")) + "/"
apply_manuscript_style()

# 日期（UTC）
target_md_list = ["09-18", "09-19", "09-20", "09-21", "09-22",
                  "09-23", "09-24", "09-25", "09-26", "09-27"]
target_hour_utc = 6  # 06:00 UTC = 14:00 LST (北京时间)

# 风场设置
wind_step = 6  # 抽稀步长
wind_scale = 150  # 箭头比例

ozone_cmap = "RdBu_r"
pressure_cmap = "RdBu_r"


# 数据处理函数
def get_data_indices(ncfile):
    # 获取所有时间
    times = extract_times(ncfile, timeidx=None, method="cat")
    indices = []
    found_dates = []

    # 转为 pandas datetime
    ts_list = pd.to_datetime(times)

    for i, ts in enumerate(ts_list):
        current_md = ts.strftime("%m-%d")
        current_hour = ts.hour

        # 匹配日期 和 小时 (UTC 06:00)
        if (current_md in target_md_list) and (current_hour == target_hour_utc):
            indices.append(i)
            found_dates.append(ts.strftime("%Y-%m-%d %H:%M"))

    print(f"找到 {len(indices)} 个符合的时间点: {found_dates}")
    return indices


# 绘图
def plot_panel(ncfile, time_indices, var_type="O3"):
    # 读取第一帧获取投影信息
    try:
        p_demo = getvar(ncfile, "T2", timeidx=0)
        cart_proj = get_cartopy(p_demo)
    except:
        print("警告投影")
        cart_proj = ccrs.PlateCarree()

    fig = plt.figure(figsize=(20, 8))
    # 循环创建子图
    axes = []
    for i in range(10):
        ax = fig.add_subplot(2, 5, i + 1, projection=cart_proj)
        axes.append(ax)

    # 画
    for i, time_idx in enumerate(time_indices):
        if i >= 10: break

        ax = axes[i]

        u10 = getvar(ncfile, "U10", timeidx=time_idx)
        v10 = getvar(ncfile, "V10", timeidx=time_idx)
        lats, lons = latlon_coords(u10)

        if var_type == "O3":
            o3_ppm = getvar(ncfile, "o3", timeidx=time_idx)
            if o3_ppm.ndim == 3:
                o3_surf_ppm = o3_ppm[0, :, :]  # 取底层
            else:
                o3_surf_ppm = o3_ppm

            # 读取气象要素用于换算
            P = getvar(ncfile, "P", timeidx=time_idx)
            PB = getvar(ncfile, "PB", timeidx=time_idx)
            T = getvar(ncfile, "T", timeidx=time_idx)

            full_p = P[0, :, :] + PB[0, :, :]
            # 位温 -> 实际温度
            full_t = (T[0, :, :] + 300) * ((full_p / 100000.0) ** 0.2854)

            #  ppmv -> ug/m3
            val_to_plot = o3_surf_ppm * (48.00 * full_p) / (8.314 * full_t)

            levels = np.arange(0, 260, 20)
            cmap = ozone_cmap
            title_prefix = "Surface O3"
            unit_label = "$\\mu g/m^3$"

        elif var_type == "PSFC":
            psfc = getvar(ncfile, "PSFC", timeidx=time_idx)
            val_to_plot = psfc / 100.0  # Pa -> hPa

            # 设置气压的图参
            levels = np.arange(980, 1020, 3)
            cmap = pressure_cmap
            title_prefix = "Surface Pressure"
            unit_label = "hPa"

        contour = ax.contourf(to_np(lons), to_np(lats), to_np(val_to_plot),
                              levels=levels, cmap=cmap,
                              transform=ccrs.PlateCarree(),
                              extend='both')

        # 风场
        skip = (slice(None, None, wind_step), slice(None, None, wind_step))
        ax.quiver(to_np(lons)[skip], to_np(lats)[skip],
                  to_np(u10)[skip], to_np(v10)[skip],
                  transform=ccrs.PlateCarree(),
                  scale=wind_scale, width=0.003, headwidth=4, color='black')

        # 地图要素
        ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
        ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=':')
        add_outside_map_ticks(
            ax,
            show_left=(i % 5 == 0),
            show_bottom=(i // 5 == 1),
            xpadding=6,
            ypadding=6,
        )

        # 设置范围
        try:
            ax.set_xlim(cartopy_xlim(u10))
            ax.set_ylim(cartopy_ylim(u10))
        except:
            pass

        # 标题统一使用当地时间（LST）
        ts_utc = pd.to_datetime(extract_times(ncfile, timeidx=time_idx))
        ts_lst = ts_utc + pd.Timedelta(hours=8)
        ax.set_title(
            ts_lst.strftime("%Y-%m-%d %H:%M LST"),
            fontsize=14,
            fontweight='bold',
            pad=8,
        )

    # Tighten the gap between the two subplot rows while leaving more room
    # between the bottom-row longitude labels and the shared colorbar.
    fig.subplots_adjust(bottom=0.20, wspace=0.1, hspace=0.10)
    cbar_ax = fig.add_axes([0.15, 0.06, 0.7, 0.03])
    cbar = fig.colorbar(contour, cax=cbar_ax, orientation='horizontal')
    cbar.set_label(f"{title_prefix} ({unit_label})", fontsize=12)

    # 保存
    save_name = f"{output_dir}Fig3_Replicated_{var_type}.png"
    png_path, pdf_path = save_figure(fig, save_name, dpi=300)
    print(f"图片已保存: {png_path}")
    print(f"图片已保存: {pdf_path}")
    # plt.show()


# 执行块
if __name__ == "__main__":
    try:
        print(f"正在读取文件: {wrf_file_path}")
        ncfile = Dataset(wrf_file_path)

        # 获取符合要求的时间索引
        indices = get_data_indices(ncfile)

        if len(indices) == 0:
            print("错误：未找到符合 06:00 UTC 的数据。")
            print(f"目标日期: {target_md_list}")
        else:
            # 气压图
            plot_panel(ncfile, indices, var_type="PSFC")

            # 臭氧图
            plot_panel(ncfile, indices, var_type="O3")

    except Exception as e:
        import traceback

        traceback.print_exc()
        print(f"发生错误: {e}")
