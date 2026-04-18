from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from wrf import (
    cartopy_xlim,
    cartopy_ylim,
    extract_times,
    get_cartopy,
    getvar,
    latlon_coords,
    to_np,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure


apply_manuscript_style()

OUTPUT_DIR = ensure_dir(PATHS["results_supplement_root"] / "fnr_regime")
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
FNR_CONTINUOUS_MAX = 4.0
FIGURE_FONT_SIZE = 16

DOMAIN_CONFIGS = {
    "d01": {
        "wrf_file": PATHS["wrf_d01_file"],
        "legacy_discrete_name": "Fig3_style_FNR_Regime_10panels.png",
        "discrete_name": "Fig3_style_FNR_Regime_10panels_d01.png",
        "continuous_name": "Fig3_style_FNR_Continuous_10panels_d01.png",
    },
    "d02": {
        "wrf_file": PATHS["wrf_d02_file"],
        "discrete_name": "Fig3_style_FNR_Regime_10panels_d02.png",
        "continuous_name": "Fig3_style_FNR_Continuous_10panels_d02.png",
    },
}


def build_mda8_reference_colors() -> dict[str, str]:
    cmap = plt.get_cmap("RdBu_r")
    max_value = 240.0
    return {
        "nox_limited": mcolors.to_hex(cmap(90.0 / max_value)),
        "transition": mcolors.to_hex(cmap(150.0 / max_value)),
        "voc_limited": mcolors.to_hex(cmap(210.0 / max_value)),
    }


REFERENCE_COLORS = build_mda8_reference_colors()


def get_time_indices(ncfile: Dataset) -> list[int]:
    times = extract_times(ncfile, timeidx=None, method="cat")
    ts_list = pd.to_datetime(times)
    indices: list[int] = []
    for i, ts in enumerate(ts_list):
        if ts.strftime("%m-%d") in TARGET_MD_LIST and ts.hour == TARGET_HOUR_UTC:
            indices.append(i)
    print(f"Found {len(indices)} target FNR times.")
    return indices


def calc_fnr_ratio(ncfile: Dataset, timeidx: int, eps: float = 1e-6):
    hcho = getvar(ncfile, "hcho", timeidx=timeidx)
    no2 = getvar(ncfile, "no2", timeidx=timeidx)

    if hcho.ndim == 3:
        hcho = hcho[0, :, :]
    if no2.ndim == 3:
        no2 = no2[0, :, :]

    return hcho / (no2 + eps)


def build_axes(ncfile: Dataset):
    demo = getvar(ncfile, "T2", timeidx=0)
    try:
        cart_proj = get_cartopy(demo)
    except Exception:
        cart_proj = ccrs.PlateCarree()
    fig = plt.figure(figsize=(20, 8))
    axes = [fig.add_subplot(2, 5, i + 1, projection=cart_proj) for i in range(10)]
    return fig, axes, cart_proj


def decorate_axis(ax, template_field, lats, lons, index: int) -> None:
    ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5, linestyle=":")
    gl = add_outside_map_ticks(
        ax,
        show_left=(index % 5 == 0),
        show_bottom=(index // 5 == 1),
        fontsize=FIGURE_FONT_SIZE,
        xpadding=6,
        ypadding=6,
    )
    gl.xlocator = mticker.MaxNLocator(nbins=4, integer=True)
    gl.ylocator = mticker.MaxNLocator(nbins=4, integer=True)
    try:
        ax.set_xlim(cartopy_xlim(template_field))
        ax.set_ylim(cartopy_ylim(template_field))
    except Exception:
        pass


def set_panel_title(ax, ncfile: Dataset, timeidx: int) -> None:
    ts_utc = pd.to_datetime(extract_times(ncfile, timeidx=timeidx))
    ts_lst = ts_utc + pd.Timedelta(hours=8)
    ax.set_title(
        ts_lst.strftime("%Y-%m-%d %H:%M LST"),
        fontsize=FIGURE_FONT_SIZE,
        fontweight="bold",
        pad=8,
    )


def plot_discrete_regime(ncfile: Dataset, time_indices: list[int], *, save_target: Path) -> None:
    fig, axes, _ = build_axes(ncfile)
    levels = [0.0, 1.0, 2.0, 10.0]
    cmap = mcolors.ListedColormap(
        [
            REFERENCE_COLORS["voc_limited"],
            REFERENCE_COLORS["transition"],
            REFERENCE_COLORS["nox_limited"],
        ]
    )
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    last_mappable = None

    for i, timeidx in enumerate(time_indices[:10]):
        ax = axes[i]
        ratio = calc_fnr_ratio(ncfile, timeidx)
        template_field = getvar(ncfile, "U10", timeidx=timeidx)
        lats, lons = latlon_coords(template_field)
        decorate_axis(ax, template_field, lats, lons, i)
        last_mappable = ax.pcolormesh(
            to_np(lons),
            to_np(lats),
            np.clip(to_np(ratio), levels[0], levels[-1]),
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            shading="auto",
        )
        set_panel_title(ax, ncfile, timeidx)

    fig.subplots_adjust(bottom=0.20, wspace=0.10, hspace=0.10)
    cbar_ax = fig.add_axes([0.15, 0.06, 0.70, 0.03])
    cbar = fig.colorbar(last_mappable, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_label("O$_3$ Formation Regime (HCHO / NO$_2$)", fontsize=FIGURE_FONT_SIZE)
    cbar.set_ticks([0.5, 1.5, 2.5])
    cbar.set_ticklabels(["VOC-limited (<1)", "Transition (1-2)", "NOx-limited (>2)"])
    cbar.ax.tick_params(length=0, labelsize=FIGURE_FONT_SIZE)
    png_path, pdf_path = save_figure(fig, save_target, dpi=300)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def plot_continuous_ratio(ncfile: Dataset, time_indices: list[int], *, save_target: Path) -> None:
    fig, axes, _ = build_axes(ncfile)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "fnr_continuous",
        [
            REFERENCE_COLORS["voc_limited"],
            REFERENCE_COLORS["transition"],
            REFERENCE_COLORS["nox_limited"],
        ],
    )
    norm = mcolors.Normalize(vmin=0.0, vmax=FNR_CONTINUOUS_MAX)
    last_mappable = None

    for i, timeidx in enumerate(time_indices[:10]):
        ax = axes[i]
        ratio = np.clip(to_np(calc_fnr_ratio(ncfile, timeidx)), 0.0, FNR_CONTINUOUS_MAX)
        template_field = getvar(ncfile, "U10", timeidx=timeidx)
        lats, lons = latlon_coords(template_field)
        decorate_axis(ax, template_field, lats, lons, i)
        last_mappable = ax.pcolormesh(
            to_np(lons),
            to_np(lats),
            ratio,
            transform=ccrs.PlateCarree(),
            cmap=cmap,
            norm=norm,
            shading="auto",
        )
        contours = ax.contour(
            to_np(lons),
            to_np(lats),
            ratio,
            levels=[1.0, 2.0],
            colors=["#4d4d4d", "#4d4d4d"],
            linewidths=[0.8, 1.0],
            linestyles=["--", "-"],
            transform=ccrs.PlateCarree(),
        )
        ax.clabel(contours, fmt={1.0: "1", 2.0: "2"}, fontsize=FIGURE_FONT_SIZE, inline=True)
        set_panel_title(ax, ncfile, timeidx)

    fig.subplots_adjust(bottom=0.20, wspace=0.10, hspace=0.10)
    cbar_ax = fig.add_axes([0.15, 0.06, 0.70, 0.03])
    cbar = fig.colorbar(last_mappable, cax=cbar_ax, orientation="horizontal", extend="max")
    cbar.set_label("HCHO / NO$_2$ Ratio", fontsize=FIGURE_FONT_SIZE)
    cbar.set_ticks([0, 1, 2, 3, 4])
    cbar.ax.tick_params(labelsize=FIGURE_FONT_SIZE)
    png_path, pdf_path = save_figure(fig, save_target, dpi=300)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")


def run_domain(domain_key: str, config: dict[str, str | Path]) -> None:
    wrf_file = Path(config["wrf_file"])
    print(f"[{domain_key}] reading {wrf_file}")
    nc = Dataset(wrf_file)
    try:
        indices = get_time_indices(nc)
        if not indices:
            raise RuntimeError(f"No matching times found for {domain_key}.")

        discrete_target = OUTPUT_DIR / str(config["discrete_name"])
        plot_discrete_regime(nc, indices, save_target=discrete_target)

        legacy_name = config.get("legacy_discrete_name")
        if legacy_name:
            plot_discrete_regime(nc, indices, save_target=OUTPUT_DIR / str(legacy_name))

        continuous_target = OUTPUT_DIR / str(config["continuous_name"])
        plot_continuous_ratio(nc, indices, save_target=continuous_target)
    finally:
        nc.close()


def main() -> None:
    for domain_key, config in DOMAIN_CONFIGS.items():
        run_domain(domain_key, config)


if __name__ == "__main__":
    main()
