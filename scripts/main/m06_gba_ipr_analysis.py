from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from wrf import extract_times, ll_to_xy, to_np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure


WRF_D02_DIAG_FILE = str(PATHS["wrf_d02_diag_file"])
IPR_ROOT_DIR = ensure_dir(PATHS["results_main_root"] / "ipr")
SURFACE_OUTPUT_DIR = ensure_dir(IPR_ROOT_DIR / "surface_layer")
LOWER_TROP_OUTPUT_DIR = ensure_dir(IPR_ROOT_DIR / "lower_troposphere")

apply_manuscript_style()

IPR_FIGSIZE = (14, 6)
IPR_FONT_SIZE = 20
IPR_STORM_LABEL_SIZE = 17
SHADE_ALPHA = 0.08

DATA_START_UTC = pd.Timestamp("2025-09-17 18:00")
DATA_END_UTC = pd.Timestamp("2025-09-27 18:00")
PLOT_START_UTC = pd.Timestamp("2025-09-17 12:00")
PLOT_END_UTC = pd.Timestamp("2025-09-28 06:00")

REGIONAL_TYPHOON_WINDOWS = [
    ("2025-09-18 08:00", "2025-09-20 04:00", "MINA"),
    ("2025-09-20 14:00", "2025-09-25 06:00", "RAGASA"),
    ("2025-09-27 01:00", "2025-09-27 23:00", "BUALOI"),
]

CITIES = {
    "Guangzhou": {"lat": 23.13, "lon": 113.26},
    "Shenzhen": {"lat": 22.54, "lon": 114.06},
    "Hong_Kong": {"lat": 22.31, "lon": 114.17},
    "Macau": {"lat": 22.19, "lon": 113.54},
    "Zhuhai": {"lat": 22.27, "lon": 113.57},
    "Foshan": {"lat": 23.02, "lon": 113.12},
    "Dongguan": {"lat": 23.05, "lon": 113.75},
    "Huizhou": {"lat": 23.11, "lon": 114.41},
    "Zhongshan": {"lat": 22.51, "lon": 113.39},
    "Jiangmen": {"lat": 22.58, "lon": 113.08},
    "Zhaoqing": {"lat": 23.04, "lon": 112.46},
}

# Main-text IPR processes recommended for this manuscript:
# CHEM, H_ADV, V_ADV, and V_MIX.
# CONV exists in the diagnostics, but it is not central to the current
# transport-compression storyline and is therefore omitted from the main figures.
PROCESS_SPECS = [
    ("CHEM", "chem_o3", "#D73027"),
    ("H_ADV", "advh_o3", "#4575B4"),
    ("V_MIX", "vmix_o3", "#FC8D59"),
    ("V_ADV", "advz_o3", "#91BFDB"),
]
PROCESS_ORDER = [name for name, _, _ in PROCESS_SPECS]
PROCESS_COLORS = {name: color for name, _, color in PROCESS_SPECS}

SURFACE_LAYER_INDEX = 0
LOWER_TROP_START = 5
LOWER_TROP_STOP = 12  # Python slicing; corresponds to model layers 5-11
LOWER_TROP_LABEL = "Layers 5-11 sum"
NET_COLOR = "black"


def load_times(ncfile: Dataset) -> pd.DatetimeIndex:
    times = extract_times(ncfile, timeidx=None, method="cat")
    return pd.to_datetime(times)


def compute_dt_hours(times: pd.DatetimeIndex) -> np.ndarray:
    if len(times) < 2:
        return np.array([1.0], dtype=float)
    dt_hours = np.diff(times.to_numpy()) / np.timedelta64(1, "h")
    dt_hours = np.asarray(dt_hours, dtype=float)
    first_step = float(np.nanmedian(dt_hours[np.isfinite(dt_hours) & (dt_hours > 0)]))
    if not np.isfinite(first_step):
        first_step = 1.0
    return np.concatenate(([first_step], dt_hours))


def cumulative_to_tendency(series: np.ndarray, dt_hours: np.ndarray) -> np.ndarray:
    increments = np.diff(series, prepend=series[0])
    return increments / dt_hours


def extract_city_ipr(
    ncfile: Dataset,
    city_name: str,
    city_coords: dict[str, float],
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    print(f"[{city_name}] extracting surface and lower-tropospheric IPR ...")

    times = load_times(ncfile)
    dt_hours = compute_dt_hours(times)

    loc = ll_to_xy(ncfile, city_coords["lat"], city_coords["lon"])
    iy, ix = int(to_np(loc[1])), int(to_np(loc[0]))

    if ix < 0 or ix >= ncfile.dimensions["west_east"].size or iy < 0 or iy >= ncfile.dimensions["south_north"].size:
        print(f"City {city_name} is outside the model domain. Skipping.")
        return None, None

    data_surface: dict[str, np.ndarray] = {}
    data_lower_trop: dict[str, np.ndarray] = {}

    for proc_name, var_name, _ in PROCESS_SPECS:
        var_data = np.asarray(ncfile.variables[var_name][:, :, iy, ix], dtype=float)
        surf_cumulative = var_data[:, SURFACE_LAYER_INDEX]
        lower_trop_cumulative = np.sum(var_data[:, LOWER_TROP_START:LOWER_TROP_STOP], axis=1)

        data_surface[proc_name] = cumulative_to_tendency(surf_cumulative, dt_hours)
        data_lower_trop[proc_name] = cumulative_to_tendency(lower_trop_cumulative, dt_hours)

    o3_data = np.asarray(ncfile.variables["o3"][:, :, iy, ix], dtype=float)
    surf_o3 = o3_data[:, SURFACE_LAYER_INDEX]
    lower_trop_o3 = np.sum(o3_data[:, LOWER_TROP_START:LOWER_TROP_STOP], axis=1)

    data_surface["NET"] = cumulative_to_tendency(surf_o3, dt_hours)
    data_lower_trop["NET"] = cumulative_to_tendency(lower_trop_o3, dt_hours)

    df_surface = pd.DataFrame(data_surface, index=times)
    df_lower_trop = pd.DataFrame(data_lower_trop, index=times)

    mask = (df_surface.index >= DATA_START_UTC) & (df_surface.index <= DATA_END_UTC)
    return df_surface.loc[mask], df_lower_trop.loc[mask]


def add_typhoon_background(ax: plt.Axes) -> None:
    for start_str, end_str, label in REGIONAL_TYPHOON_WINDOWS:
        start_time = pd.to_datetime(start_str)
        end_time = pd.to_datetime(end_str)
        midpoint = start_time + (end_time - start_time) / 2
        ax.axvspan(start_time, end_time, color="grey", alpha=SHADE_ALPHA, zorder=0)
        ax.text(
            midpoint,
            0.98,
            label,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=IPR_STORM_LABEL_SIZE,
            fontweight="bold",
            color="dimgray",
            zorder=5,
        )


def nice_symmetric_limit(value: float) -> float:
    if value <= 0.5:
        step = 0.05
    elif value <= 1.0:
        step = 0.1
    elif value <= 2.0:
        step = 0.2
    else:
        step = 0.5
    return float(np.ceil(value / step) * step)


def compute_frame_ylim(df: pd.DataFrame) -> float:
    pos_total = df[PROCESS_ORDER].clip(lower=0).sum(axis=1)
    neg_total = df[PROCESS_ORDER].clip(upper=0).sum(axis=1)
    stack_abs = max(float(np.nanmax(np.abs(pos_total))), float(np.nanmax(np.abs(neg_total))))
    net_abs = float(np.nanmax(np.abs(df["NET"])))
    return nice_symmetric_limit(max(stack_abs, net_abs) * 1.05)


def format_ipr_axis(ax: plt.Axes, title: str, ylim_abs: float) -> None:
    ax.set_xlim(PLOT_START_UTC, PLOT_END_UTC)
    ax.set_xlabel("Time (UTC)", fontsize=IPR_FONT_SIZE)
    ax.set_ylabel("Tendency (ppmv h$^{-1}$)", fontsize=IPR_FONT_SIZE)
    ax.set_ylim(-ylim_abs, ylim_abs)
    ax.set_title(title, fontsize=IPR_FONT_SIZE, fontweight="bold", pad=10)
    ax.tick_params(axis="both", labelsize=IPR_FONT_SIZE)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=6))
    ax.grid(True, linestyle=":", alpha=0.55, zorder=1)
    ax.axhline(0.0, color="0.35", linewidth=1.0, zorder=2)


def plot_ipr_bars(ax: plt.Axes, df: pd.DataFrame, title: str, ylim_abs: float) -> None:
    df_pos = df[PROCESS_ORDER].clip(lower=0)
    df_neg = df[PROCESS_ORDER].clip(upper=0)
    bottom_pos = df_pos.cumsum(axis=1).shift(1, axis=1).fillna(0)
    bottom_neg = df_neg.cumsum(axis=1).shift(1, axis=1).fillna(0)

    width_days = 0.035

    for process_name in PROCESS_ORDER:
        color = PROCESS_COLORS[process_name]
        ax.bar(
            df.index,
            df_pos[process_name],
            bottom=bottom_pos[process_name],
            width=width_days,
            color=color,
            edgecolor="none",
            align="center",
            alpha=0.95,
            zorder=3,
        )
        ax.bar(
            df.index,
            df_neg[process_name],
            bottom=bottom_neg[process_name],
            width=width_days,
            color=color,
            edgecolor="none",
            align="center",
            alpha=0.95,
            zorder=3,
        )

    ax.plot(
        df.index,
        df["NET"],
        color=NET_COLOR,
        linewidth=2.0,
        zorder=4,
    )

    add_typhoon_background(ax)
    format_ipr_axis(ax, title, ylim_abs)


def save_ipr_legend() -> None:
    legend_handles = [Line2D([0], [0], color=NET_COLOR, linewidth=2.0, label="NET Change")]
    legend_handles.extend(
        Patch(facecolor=PROCESS_COLORS[process_name], edgecolor="none", label=process_name)
        for process_name in PROCESS_ORDER
    )

    fig, ax = plt.subplots(figsize=(18, 2.2))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.92)
    ax.axis("off")
    ax.legend(
        handles=legend_handles,
        loc="center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=IPR_FONT_SIZE,
        handlelength=1.8,
        columnspacing=1.4,
    )
    save_path = IPR_ROOT_DIR / "IPR_Process_Legend.png"
    png_path, pdf_path = save_figure(fig, save_path, dpi=300, tight=False)
    print(f"IPR legend saved: {png_path}")
    print(f"IPR legend saved: {pdf_path}")


def save_city_ipr_figure(
    df: pd.DataFrame,
    *,
    city_name: str,
    layer_key: str,
    title: str,
    output_dir: Path,
) -> None:
    fig, ax = plt.subplots(figsize=IPR_FIGSIZE)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.88)
    plot_ipr_bars(ax, df, title, compute_frame_ylim(df))

    save_path = output_dir / f"IPR_{layer_key}_{city_name}.png"
    png_path, pdf_path = save_figure(fig, save_path, dpi=300, tight=False)
    print(f"IPR figure saved: {png_path}")
    print(f"IPR figure saved: {pdf_path}")


def remove_legacy_combined_outputs() -> None:
    for legacy_path in IPR_ROOT_DIR.glob("Stacked_IPR_*"):
        if legacy_path.is_file():
            legacy_path.unlink()


if __name__ == "__main__":
    try:
        print(f"Reading file: {WRF_D02_DIAG_FILE}")
        remove_legacy_combined_outputs()

        with Dataset(WRF_D02_DIAG_FILE) as ncfile:
            surface_frames: dict[str, pd.DataFrame] = {}
            lower_trop_frames: dict[str, pd.DataFrame] = {}
            for city_name, coords in CITIES.items():
                df_surface, df_lower_trop = extract_city_ipr(ncfile, city_name, coords)
                if df_surface is None or df_lower_trop is None:
                    continue

                surface_frames[city_name] = df_surface
                lower_trop_frames[city_name] = df_lower_trop

            for city_name in CITIES:
                if city_name not in surface_frames or city_name not in lower_trop_frames:
                    continue

                save_city_ipr_figure(
                    surface_frames[city_name],
                    city_name=city_name,
                    layer_key="Surface_L0",
                    title=f"Surface O3 IPR in {city_name}",
                    output_dir=SURFACE_OUTPUT_DIR,
                )
                save_city_ipr_figure(
                    lower_trop_frames[city_name],
                    city_name=city_name,
                    layer_key="LowerTroposphere_L5_L11",
                    title=f"Lower-tropospheric O3 IPR in {city_name}",
                    output_dir=LOWER_TROP_OUTPUT_DIR,
                )

        save_ipr_legend()

    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"IPR plotting failed: {exc}")
        raise
