from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from wrf import CoordPair, extract_times, getvar, to_np, vertcross


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure


apply_manuscript_style()

WRF_FILE = str(PATHS["wrf_d02_file"])
OUTPUT_DIR = ensure_dir(PATHS["results_supplement_root"] / "stability")
TARGET_MD_LIST = [
    "09-18",
    "09-19",
    "09-20",
    "09-21",
    "09-22",
    "09-23",
    "09-24",
    "09-25",
    "09-26",
    "09-27",
]
TARGET_HOUR_UTC = 6
START_POINT = CoordPair(lat=21.8, lon=114.2)
END_POINT = CoordPair(lat=23.3, lon=113.1)
PLOT_MAX_HEIGHT = 4000
O3_LEVELS = np.arange(0, 211, 10)
STABILITY_LEVELS = [0.4, 0.6, 0.8, 1.0]
STABILITY_COLORS = plt.cm.Purples(np.linspace(0.78, 0.98, len(STABILITY_LEVELS)))
SINGLE_FIGSIZE = (12, 7)
PANEL_FIGSIZE = (12.5, 16)


def build_tick_positions(data: dict[str, object], count: int) -> tuple[np.ndarray, list[str]]:
    xs = np.asarray(data["xs"])
    x_lats = np.asarray(data["x_lats"])
    x_lons = np.asarray(data["x_lons"])
    indices = np.linspace(0, len(xs) - 1, count, dtype=int)
    labels = [f"{x_lats[i]:.2f}N\n{x_lons[i]:.2f}E" for i in indices]
    return indices, labels


def get_target_indices(ncfile: Dataset) -> list[int]:
    times = pd.to_datetime(extract_times(ncfile, timeidx=None, method="cat"))
    return [i for i, ts in enumerate(times) if ts.strftime("%m-%d") in TARGET_MD_LIST and ts.hour == TARGET_HOUR_UTC]


def build_stability_data(ncfile: Dataset, time_idx: int) -> dict[str, object]:
    z = getvar(ncfile, "z", timeidx=time_idx)
    o3 = getvar(ncfile, "o3", timeidx=time_idx)
    th = getvar(ncfile, "th", timeidx=time_idx)
    ua = getvar(ncfile, "ua", timeidx=time_idx)
    va = getvar(ncfile, "va", timeidx=time_idx)
    wa = getvar(ncfile, "wa", timeidx=time_idx)
    p = getvar(ncfile, "P", timeidx=time_idx)
    pb = getvar(ncfile, "PB", timeidx=time_idx)
    t = getvar(ncfile, "T", timeidx=time_idx)

    full_p = p + pb
    full_t = (t + 300.0) * ((full_p / 100000.0) ** 0.2854)
    o3_ugm3 = o3 * (48.0 * full_p) / (8.314 * full_t)

    o3_cross = vertcross(o3_ugm3, z, wrfin=ncfile, start_point=START_POINT, end_point=END_POINT, latlon=True)
    th_cross = vertcross(th, z, wrfin=ncfile, start_point=START_POINT, end_point=END_POINT, latlon=True)
    z_cross = vertcross(z, z, wrfin=ncfile, start_point=START_POINT, end_point=END_POINT, latlon=True)
    u_cross = vertcross(ua, z, wrfin=ncfile, start_point=START_POINT, end_point=END_POINT, latlon=True)
    v_cross = vertcross(va, z, wrfin=ncfile, start_point=START_POINT, end_point=END_POINT, latlon=True)
    w_cross = vertcross(wa, z, wrfin=ncfile, start_point=START_POINT, end_point=END_POINT, latlon=True)

    th_np = to_np(th_cross)
    z_np = to_np(z_cross)
    d_th = np.gradient(th_np, axis=0)
    d_z = np.gradient(z_np, axis=0)
    d_z[d_z == 0] = 1e-6
    stability = (d_th / d_z) * 100.0

    lat1, lon1 = START_POINT.lat, START_POINT.lon
    lat2, lon2 = END_POINT.lat, END_POINT.lon
    dx = (lon2 - lon1) * np.cos(np.radians((lat1 + lat2) / 2))
    dy = lat2 - lat1
    cut_angle = np.arctan2(dy, dx)
    projected_wind = to_np(u_cross) * np.cos(cut_angle) + to_np(v_cross) * np.sin(cut_angle)
    w_scaled = to_np(w_cross) * 50.0
    magnitude = np.sqrt(projected_wind ** 2 + w_scaled ** 2) + 1e-6
    u_norm = projected_wind / magnitude
    w_norm = w_scaled / magnitude

    coord_pairs = to_np(o3_cross.coords["xy_loc"])
    x_lats = [pair.lat for pair in coord_pairs]
    x_lons = [pair.lon for pair in coord_pairs]
    xs = np.arange(o3_cross.shape[1])
    ys = to_np(o3_cross.coords["vertical"])
    city_lats = {"HK": 22.3, "SZ": 22.5, "GZ": 23.1}
    city_indices = {name: int(np.abs(np.array(x_lats) - lat).argmin()) for name, lat in city_lats.items()}

    ts_utc = pd.to_datetime(extract_times(ncfile, timeidx=time_idx))
    ts_lst = ts_utc + pd.Timedelta(hours=8)

    return {
        "xs": xs,
        "ys": ys,
        "o3": to_np(o3_cross),
        "theta": th_np,
        "stability": stability,
        "u_norm": u_norm,
        "w_norm": w_norm,
        "x_lats": x_lats,
        "x_lons": x_lons,
        "city_indices": city_indices,
        "panel_title": ts_lst.strftime("%Y-%m-%d %H:%M LST"),
        "file_stamp": ts_lst.strftime("%Y-%m-%d_%H%M_LST"),
    }


def draw_stability(ax, data: dict[str, object], *, show_xticks: bool, show_yticks: bool, tick_count: int):
    mesh = ax.contourf(data["xs"], data["ys"], data["o3"], levels=O3_LEVELS, cmap="RdBu_r", extend="max")
    cs = ax.contour(
        data["xs"],
        data["ys"],
        data["stability"],
        levels=STABILITY_LEVELS,
        colors=STABILITY_COLORS,
        linewidths=1.9,
        alpha=1.0,
    )
    ax.clabel(cs, inline=True, fontsize=12, fmt="%.1f")
    ax.quiver(
        data["xs"][::6],
        data["ys"][::6],
        data["u_norm"][::6, ::6],
        data["w_norm"][::6, ::6],
        scale=25,
        width=0.003,
        headwidth=3.5,
        color="k",
        alpha=0.6,
        pivot="mid",
    )

    ax.set_ylim(0, PLOT_MAX_HEIGHT)
    x_indices, x_labels = build_tick_positions(data, tick_count)
    ax.set_xticks(x_indices)
    if show_xticks:
        ax.set_xticklabels(x_labels, fontsize=14)
    else:
        ax.set_xticklabels([])
    if not show_yticks:
        ax.set_yticklabels([])
    ax.tick_params(axis="y", labelsize=14)
    for city, idx in data["city_indices"].items():
        ax.axvline(x=idx, color="gray", linestyle=":", alpha=0.5)
        if show_xticks:
            ax.text(
                idx,
                -0.22,
                city,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=12,
                fontweight="normal",
                clip_on=False,
            )
    return mesh


def save_single_day(data: dict[str, object]) -> None:
    fig, ax = plt.subplots(figsize=SINGLE_FIGSIZE)
    mesh = draw_stability(ax, data, show_xticks=True, show_yticks=True, tick_count=5)
    fig.subplots_adjust(bottom=0.22)
    ax.set_ylabel("Height (m)", fontsize=14)
    ax.set_xlabel("Location Coordinates", fontsize=14)
    ax.set_title(data["panel_title"], fontsize=14, fontweight="bold", pad=8)
    cbar = fig.colorbar(mesh, ax=ax)
    cbar.set_label("O3 ($\\mu g/m^3$)", fontsize=14)
    cbar.set_ticks(np.arange(0, 211, 30))
    cbar.ax.tick_params(labelsize=14)
    save_target = OUTPUT_DIR / f"Fig4_Stability_Proof_{data['file_stamp']}.png"
    save_figure(fig, save_target, dpi=300)


def save_panel(all_data: list[dict[str, object]]) -> None:
    fig, axes = plt.subplots(5, 2, figsize=PANEL_FIGSIZE)
    axes = axes.flatten(order="F")
    last_mesh = None
    for i, data in enumerate(all_data):
        last_mesh = draw_stability(
            axes[i],
            data,
            show_xticks=(i % 5 == 4),
            show_yticks=(i < 5),
            tick_count=2,
        )
        if i < 5:
            axes[i].set_ylabel("Height (m)", fontsize=14)
        axes[i].set_title(data["panel_title"], fontsize=14, fontweight="bold", pad=6)

    fig.subplots_adjust(bottom=0.14, top=0.97, left=0.08, right=0.92, wspace=0.18, hspace=0.28)
    cbar_ax = fig.add_axes([0.18, 0.05, 0.64, 0.016])
    cbar = fig.colorbar(last_mesh, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_label("O3 ($\\mu g/m^3$)", fontsize=14)
    cbar.set_ticks(np.arange(0, 211, 30))
    cbar.ax.tick_params(labelsize=14)

    save_figure(fig, OUTPUT_DIR / "Fig4_Stability_Proof.png", dpi=300, close=False)
    save_figure(fig, OUTPUT_DIR / "Fig4_Stability_Proof_2x5.png", dpi=300)
    save_figure(fig, OUTPUT_DIR / "Fig4_Stability_Proof_5x2.png", dpi=300)


def main() -> None:
    with Dataset(WRF_FILE) as ncfile:
        indices = get_target_indices(ncfile)
        all_data = [build_stability_data(ncfile, idx) for idx in indices]
    for data in all_data:
        save_single_day(data)
    save_panel(all_data)


if __name__ == "__main__":
    main()
