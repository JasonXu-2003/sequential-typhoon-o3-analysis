#!/usr/bin/env python3
"""Render publication-style HYSPLIT backward trajectory figures from tdump files."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import cartopy.crs as ccrs
import cartopy.feature as cfeature


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from plotting import apply_manuscript_style, save_figure  # noqa: E402


INPUT_DIR = PROJECT_ROOT / "results" / "supplement" / "hysplit_back_trajectories"
OUTPUT_DIR = INPUT_DIR / "publication_style"

CITY_COLORS = {
    "Guangzhou": "#D73027",
    "Shenzhen": "#4575B4",
    "Hong Kong": "#1A9850",
}
HEIGHT_STYLES = {
    100: "-",
    500: (0, (5, 2)),
    1000: (0, (1.2, 1.2)),
}
CITY_SHORT = {
    "Guangzhou": "GZ",
    "Shenzhen": "SZ",
    "Hong Kong": "HK",
}
RECEPTORS = {
    (23.13, 113.26): "Guangzhou",
    (22.55, 114.07): "Shenzhen",
    (22.32, 114.17): "Hong Kong",
}
CASE_TITLES = {
    "20250922_07UTC": "2025-09-22 15:00 LST",
    "20250924_07UTC": "2025-09-24 15:00 LST",
    "20250925_07UTC": "2025-09-25 15:00 LST",
    "20250926_08UTC": "2025-09-26 16:00 LST",
}
CASE_HEIGHT_MAX = {
    "20250922_07UTC": 2000,
    "20250924_07UTC": 3000,
    "20250925_07UTC": 2000,
    "20250926_08UTC": 3000,
}

MAP_EXTENT = (106.0, 128.0, 9.0, 35.0)
MAP_XTICKS = [108, 112, 116, 120, 124, 128]
MAP_YTICKS = [12, 16, 20, 24, 28, 32]
MAP_LINE_COLOR = "#7fb3e6"


@dataclass
class Point:
    traj_id: int
    dt: datetime
    age_hr: float
    lat: float
    lon: float
    height_m: float
    pressure_hpa: float
    city: str
    start_height_m: int


def parse_tdump(path: Path) -> dict[int, list[Point]]:
    with path.open() as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]

    n_traj = int(lines[2].split()[0])
    start_meta: dict[int, tuple[str, int]] = {}
    for idx in range(n_traj):
        parts = lines[3 + idx].split()
        lat = round(float(parts[4]), 2)
        lon = round(float(parts[5]), 2)
        height = int(round(float(parts[6])))
        city = RECEPTORS[(lat, lon)]
        start_meta[idx + 1] = (city, height)

    data_start = 3 + n_traj + 1
    trajs: dict[int, list[Point]] = {k: [] for k in start_meta}
    for line in lines[data_start:]:
        parts = line.split()
        if len(parts) < 12:
            continue
        traj_id = int(parts[0])
        yy, mm, dd, hh, minute = map(int, parts[2:7])
        year = 2000 + yy
        dt = datetime(year, mm, dd, hh, minute)
        age_hr = float(parts[8])
        lat = float(parts[9])
        lon = float(parts[10])
        height_m = float(parts[11])
        pressure_hpa = float(parts[12])
        city, start_height_m = start_meta[traj_id]
        trajs[traj_id].append(
            Point(
                traj_id=traj_id,
                dt=dt,
                age_hr=age_hr,
                lat=lat,
                lon=lon,
                height_m=height_m,
                pressure_hpa=pressure_hpa,
                city=city,
                start_height_m=start_height_m,
            )
        )

    for points in trajs.values():
        points.sort(key=lambda p: p.dt)
    return trajs


def format_lon(x: float, _pos: float | None = None) -> str:
    return f"{int(round(x))}\N{DEGREE SIGN}E"


def format_lat(y: float, _pos: float | None = None) -> str:
    return f"{int(round(y))}\N{DEGREE SIGN}N"


def plot_case(tdump_path: Path) -> None:
    case_key = tdump_path.stem.split("_d01_")[-1].replace("_GZ_SZ_HK", "")
    trajs = parse_tdump(tdump_path)

    end_dt_utc = min(points[-1].dt for points in trajs.values())
    end_dt_lst = end_dt_utc + timedelta(hours=8)
    title_l1 = f"48-h backward trajectories ending at {end_dt_lst:%H00 LST %d %b %Y}"
    title_l2 = "AWRF initialization: 18 UTC 17 Sep 2025"

    fig = plt.figure(figsize=(8.6, 8.9))
    ax_map = fig.add_axes([0.12, 0.305, 0.80, 0.585], projection=ccrs.PlateCarree())
    ax_h = fig.add_axes([0.12, 0.09, 0.80, 0.16])

    ax_map.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax_map.set_aspect("auto")
    ax_map.coastlines(resolution="50m", color=MAP_LINE_COLOR, linewidth=0.9, zorder=2)
    ax_map.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=MAP_LINE_COLOR, linewidth=0.5, zorder=2)
    ax_map.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linewidth=0.5,
        color=MAP_LINE_COLOR,
        alpha=0.7,
        linestyle="--",
        x_inline=False,
        y_inline=False,
    )
    ax_map.set_xticks(MAP_XTICKS, crs=ccrs.PlateCarree())
    ax_map.set_yticks(MAP_YTICKS, crs=ccrs.PlateCarree())
    ax_map.xaxis.set_major_formatter(mticker.FuncFormatter(format_lon))
    ax_map.yaxis.set_major_formatter(mticker.FuncFormatter(format_lat))
    ax_map.tick_params(axis="x", labeltop=False, labelbottom=True, pad=4)
    ax_map.tick_params(axis="y", labelleft=True, labelright=False, pad=4)
    fig.text(0.52, 0.975, title_l1, ha="center", va="top", fontsize=16, fontweight="bold")
    fig.text(0.52, 0.94, title_l2, ha="center", va="top", fontsize=16, fontweight="bold")

    # Plot each trajectory.
    for traj_id, points in trajs.items():
        city = points[0].city
        start_height = points[0].start_height_m
        color = CITY_COLORS[city]
        style = HEIGHT_STYLES[start_height]
        lons = [p.lon for p in points]
        lats = [p.lat for p in points]
        heights = [p.height_m for p in points]
        times = [p.dt + timedelta(hours=8) for p in points]

        ax_map.plot(lons, lats, color=color, linewidth=1.8, linestyle=style, transform=ccrs.PlateCarree(), zorder=3)
        ax_map.plot(
            lons[::6],
            lats[::6],
            marker="o",
            markersize=2.8,
            linestyle="None",
            markerfacecolor=color,
            markeredgecolor="none",
            transform=ccrs.PlateCarree(),
            zorder=4,
        )
        ax_h.plot(times, heights, color=color, linewidth=1.6, linestyle=style)

    # Mark receptor locations once.
    for (lat, lon), city in RECEPTORS.items():
        ax_map.plot(
            lon,
            lat,
            marker="*",
            markersize=8.5,
            markerfacecolor="black",
            markeredgecolor="white",
            markeredgewidth=0.4,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )
        dx = 0.25 if city != "Hong Kong" else 0.15
        dy = 0.20 if city == "Guangzhou" else (-0.20 if city == "Hong Kong" else -0.05)
        ax_map.text(
            lon + dx,
            lat + dy,
            CITY_SHORT[city],
            fontsize=14,
            color="black",
            transform=ccrs.PlateCarree(),
            zorder=6,
        )

    height_max = CASE_HEIGHT_MAX.get(case_key, 2000)

    ax_h.set_ylabel("Height (m AGL)")
    ax_h.set_xlabel("Time (LST)")
    ax_h.set_ylim(0, height_max)
    ax_h.grid(True, color="#d3d8de", linewidth=0.5, linestyle="--", alpha=0.7)
    ax_h.xaxis.set_major_locator(mdates.DayLocator())
    ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    if height_max <= 2000:
        yticks = [0, 1000, 2000]
    else:
        yticks = [0, 1000, 2000, 3000]
    ax_h.yaxis.set_major_locator(mticker.FixedLocator(yticks))
    ax_h.set_xlim(min(times for pts in trajs.values() for times in [pts[0].dt + timedelta(hours=8)]) - timedelta(hours=1),
                  max(times for pts in trajs.values() for times in [pts[-1].dt + timedelta(hours=8)]) + timedelta(hours=1))

    stem = tdump_path.stem.replace("HYSPLIT_BackwardTraj_d01_", "HYSPLIT_Publication_")
    save_figure(fig, OUTPUT_DIR / stem, dpi=300, tight=False)


def save_legend() -> None:
    fig, ax = plt.subplots(figsize=(8.5, 1.6))
    ax.axis("off")

    handles = []
    labels = []
    for city, color in CITY_COLORS.items():
        h, = ax.plot([], [], color=color, linewidth=2.0)
        handles.append(h)
        labels.append(city)
    for hgt, style in HEIGHT_STYLES.items():
        h, = ax.plot([], [], color="black", linewidth=1.8, linestyle=style)
        handles.append(h)
        labels.append(f"{hgt} m")

    ax.legend(
        handles,
        labels,
        ncol=6,
        loc="center",
        frameon=False,
        handlelength=2.8,
        columnspacing=1.2,
    )
    save_figure(fig, OUTPUT_DIR / "HYSPLIT_Publication_Legend", dpi=300, tight=True)


def main() -> None:
    apply_manuscript_style()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for tdump_path in sorted(INPUT_DIR.glob("*.tdump")):
        plot_case(tdump_path)
    save_legend()


if __name__ == "__main__":
    main()
