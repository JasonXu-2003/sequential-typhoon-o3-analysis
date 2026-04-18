#画的最接近的
from __future__ import annotations
from pathlib import Path
from datetime import datetime
import sys
import numpy as np

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from netCDF4 import Dataset
from wrf import getvar, to_np, smooth2d, latlon_coords

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure


WRFOUT = str(PATHS["wrf_d01_file"])

OUT_DIR = ensure_dir(PATHS["results_main_root"] / "event_setup")
OUT_FIG = OUT_DIR / "d01_tracks_3storms.png"
apply_manuscript_style()

MAP_EXTENT = [100, 140, 5, 35]
MAX_STEP_KM = 250

STORMS = [
    dict(name="Mina",
         t0="2025-09-17_18:00:00", t1="2025-09-20_23:00:00",
         seed=(18.0, 118.0),   # (lat, lon) 先粗填
         rdeg=4.0,             # 搜索半径（度），建议 3–6
         color="tab:blue"),

    dict(name="Ragasa",
         t0="2025-09-18_00:00:00", t1="2025-09-25_23:00:00",
         seed=(17.5, 128.0),
         rdeg=5.0,
         color="tab:red"),

    dict(name="BUALOI",
         t0="2025-09-26_00:00:00", t1="2025-09-27_18:00:00",  # 贴合你 wrfout 末时次
         seed=(13.0, 125.0),
         rdeg=5.0,
         color="tab:green"),
]


def to_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d_%H:%M:%S")


def decode_times_from_Times(nc: Dataset) -> list[str]:
    """
    直接从 wrfout 的 Times 变量读取（字符数组），避免 getvar(times, ALL_TIMES) 触发拷贝/pickle。
    """
    t = nc.variables["Times"][:]   # shape: (Time, DateStrLen)
    out = []
    for i in range(t.shape[0]):
        row = t[i]
        if row.dtype.kind in ("S", "U"):
            if row.dtype.kind == "S":
                out.append(b"".join(row).decode("utf-8").strip())
            else:
                out.append("".join(row).strip())
        else:
            out.append(bytes(row).decode("utf-8").strip())
    return out


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def find_min_in_window(field2d, lats2d, lons2d, center_lat, center_lon, rdeg):
    latmin, latmax = center_lat - rdeg, center_lat + rdeg
    lonmin, lonmax = center_lon - rdeg, center_lon + rdeg
    m = (lats2d >= latmin) & (lats2d <= latmax) & (lons2d >= lonmin) & (lons2d <= lonmax)
    f = np.where(m & np.isfinite(field2d), field2d, np.inf)
    if np.all(np.isinf(f)):
        return None
    j, i = np.unravel_index(np.argmin(f), f.shape)
    return float(lats2d[j, i]), float(lons2d[j, i]), float(f[j, i])


def track_storm(wrfin, time_indices, seed, rdeg):
    pts = []
    prev = None

    for k, ti in enumerate(time_indices):
        slp = getvar(wrfin, "slp", timeidx=ti)
        slp_s = smooth2d(slp, 3, cenweight=4)
        lats, lons = latlon_coords(slp_s)

        f  = to_np(slp_s)
        la = to_np(lats)
        lo = to_np(lons)

        # 第一个点：围绕 seed；后续：围绕 prev
        if prev is None:
            clat0, clon0 = seed
        else:
            clat0, clon0 = prev

        cur = find_min_in_window(f, la, lo, clat0, clon0, rdeg)
        if cur is None:
            pts.append((np.nan, np.nan))
            continue

        clat, clon, _ = cur

        # 连续性约束（防止跳到别的低压）
        if prev is not None:
            if haversine_km(prev[0], prev[1], clat, clon) > MAX_STEP_KM:
                pts.append((np.nan, np.nan))
                continue

        pts.append((clat, clon))
        prev = (clat, clon)

    return pts


def plot_segments(ax, lats, lons, color, label):
    lats = np.asarray(lats, float)
    lons = np.asarray(lons, float)
    ok = np.isfinite(lats) & np.isfinite(lons)
    if ok.sum() < 2:
        return

    seg_start = None
    has_labeled = False  # <--- 新增标志位：记录是否已经添加过图例标签

    for i in range(len(ok)):
        if ok[i] and seg_start is None:
            seg_start = i
        if (not ok[i] or i == len(ok) - 1) and seg_start is not None:
            seg_end = i if not ok[i] else i + 1

            # --- 修改开始 ---
            # 只有第一次画段时才给 label，之后都给 None
            current_label = label if not has_labeled else None

            ax.plot(lons[seg_start:seg_end], lats[seg_start:seg_end],
                    transform=ccrs.PlateCarree(), linewidth=2.5, color=color,
                    label=current_label, zorder=5)

            # 标记一下：我已经给过标签了，下次不要再给了
            if current_label is not None:
                has_labeled = True
            # --- 修改结束 ---

            ax.scatter(lons[seg_start:seg_end], lats[seg_start:seg_end],
                       transform=ccrs.PlateCarree(), s=10, color=color, zorder=6)
            seg_start = None

    idx = np.where(ok)[0]
    i0, i1 = idx[0], idx[-1]
    ax.text(lons[i0] + 0.2, lats[i0] + 0.2, f"{label} start", transform=ccrs.PlateCarree(), fontsize=9)
    ax.text(lons[i1] + 0.2, lats[i1] + 0.2, f"{label} end", transform=ccrs.PlateCarree(), fontsize=9)

def main():
    nc = Dataset(WRFOUT)
    wrfin = [nc]

    times_str = decode_times_from_Times(nc)
    times_dt = [to_dt(s) for s in times_str]

    fig = plt.figure(figsize=(10, 7))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
    ax.add_feature(cfeature.LAND, alpha=0.15)
    add_outside_map_ticks(ax)

    for st in STORMS:
        t0, t1 = to_dt(st["t0"]), to_dt(st["t1"])
        idx = [i for i, tt in enumerate(times_dt) if t0 <= tt <= t1]
        print(f"[INFO] {st['name']} timesteps in window: {len(idx)}")
        if len(idx) < 2:
            continue

        pts = track_storm(wrfin, idx, st["seed"], st["rdeg"])

        lats = [p[0] for p in pts]
        lons = [p[1] for p in pts]
        print(f"       valid points: {int(np.isfinite(lats).sum())}")

        plot_segments(ax, lats, lons, st["color"], st["name"])

    # 重要：循环结束后再关闭文件
    nc.close()

    ax.set_title("WRF d01 Simulated TC Tracks (SLP smoothed, safe time loop)")
    ax.legend(loc="upper left")
    plt.tight_layout()
    png_path, pdf_path = save_figure(plt.gcf(), OUT_FIG, dpi=300)
    print("[OK] wrote", png_path)
    print("[OK] wrote", pdf_path)

if __name__ == "__main__":
    main()
