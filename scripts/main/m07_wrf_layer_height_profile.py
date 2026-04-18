from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from wrf import ll_to_xy, to_np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure


WRF_D02_DIAG_FILE = str(PATHS["wrf_d02_diag_file"])
OUTPUT_DIR = ensure_dir(PATHS["results_main_root"] / "ipr" / "layer_height")

apply_manuscript_style()

FIGSIZE = (14, 6)
FONT_SIZE = 20
ANNOTATION_SIZE = 17
HIGHLIGHT_LAYERS = [0, 5, 11]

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


def compute_layer_height_profiles(ncfile: Dataset) -> pd.DataFrame:
    profiles = []
    layer_indices = np.arange(len(ncfile.dimensions["bottom_top"]))

    hgt = np.asarray(ncfile.variables["HGT"][:], dtype=float)
    ph = np.asarray(ncfile.variables["PH"][:], dtype=float)
    phb = np.asarray(ncfile.variables["PHB"][:], dtype=float)
    z_stag = (ph + phb) / 9.81
    z_mass = 0.5 * (z_stag[:, :-1, :, :] + z_stag[:, 1:, :, :])

    for city_name, coords in CITIES.items():
        loc = ll_to_xy(ncfile, coords["lat"], coords["lon"])
        iy, ix = int(to_np(loc[1])), int(to_np(loc[0]))
        city_agl = z_mass[:, :, iy, ix] - hgt[:, iy, ix][:, None]
        profiles.append(
            pd.DataFrame(
                {
                    "layer": layer_indices,
                    "height_m_agl": np.nanmean(city_agl, axis=0),
                    "city": city_name,
                }
            )
        )

    return pd.concat(profiles, ignore_index=True)


def plot_layer_height_profile(profile_df: pd.DataFrame) -> None:
    summary = profile_df.groupby("layer", as_index=False)["height_m_agl"].mean()

    fig, ax = plt.subplots(figsize=FIGSIZE)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.16, top=0.88)

    ax.plot(
        summary["layer"],
        summary["height_m_agl"],
        color="black",
        linewidth=2.5,
        marker="o",
        markersize=5,
        zorder=2,
    )

    x_left = -0.5
    y_offset = 0.03 * float(summary["height_m_agl"].max())
    for layer in HIGHLIGHT_LAYERS:
        y = float(summary.loc[summary["layer"] == layer, "height_m_agl"].iloc[0])
        ax.hlines(
            y=y,
            xmin=x_left,
            xmax=layer,
            colors="0.45",
            linestyles="--",
            linewidth=1.3,
            zorder=1,
        )
        label_x = max(0.35, (x_left + layer) / 2)
        ax.text(
            label_x,
            y + y_offset,
            f"{y:.0f} m",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_SIZE,
            color="dimgray",
        )

    ax.set_xlim(x_left, float(summary["layer"].max()) + 0.5)
    ax.set_xlabel("WRF model layer", fontsize=FONT_SIZE)
    ax.set_ylabel("Height above ground level (m)", fontsize=FONT_SIZE)
    ax.set_title("WRF layer-center height over GBA city locations", fontsize=FONT_SIZE, fontweight="bold", pad=10)
    ax.tick_params(axis="both", labelsize=FONT_SIZE)
    ax.grid(True, linestyle=":", alpha=0.55)

    csv_path = OUTPUT_DIR / "WRF_Layer_Height_GBA_CityMean.csv"
    summary.to_csv(csv_path, index=False, float_format="%.2f")

    save_path = OUTPUT_DIR / "WRF_Layer_Height_GBA_CityMean.png"
    png_path, pdf_path = save_figure(fig, save_path, dpi=300, tight=False)
    print(f"Layer-height figure saved: {png_path}")
    print(f"Layer-height figure saved: {pdf_path}")
    print(f"Layer-height table saved: {csv_path}")


if __name__ == "__main__":
    print(f"Reading file: {WRF_D02_DIAG_FILE}")
    with Dataset(WRF_D02_DIAG_FILE) as ncfile:
        profile_df = compute_layer_height_profiles(ncfile)
    plot_layer_height_profile(profile_df)
