from __future__ import annotations

import ast
from pathlib import Path
import sys
import warnings

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io import shapereader
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from netCDF4 import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure


WRF_D01_FILE = str(PATHS["wrf_d01_file"])
WRF_D02_FILE = str(PATHS["wrf_d02_file"])
CITY_SHP = PATHS["city_shp"]
STATION_LIST_XLSX = PATHS["station_list_xlsx"]
STATION_MAPPING_SCRIPT = PROJECT_ROOT / "scripts" / "preprocessing" / "p05_convert_bjt_to_utc_per_station.py"

OUTPUT_DIR = ensure_dir(PATHS["results_supplement_root"] / "domain_overview")
OUTPUT_D01_STATIONS = OUTPUT_DIR / "SI_Domain1_d01_with_d02_box_obs_stations.png"
OUTPUT_GBA_STATIONS = OUTPUT_DIR / "SI_GBA_11city_boundaries_obs_stations.png"
OUTPUT_D01_VERTCROSS = OUTPUT_DIR / "SI_Domain1_d01_with_d02_box_stability_locations.png"

COMMON_FIGSIZE = (7.4, 6.4)
LABEL_SIZE = 16
CITY_LABEL_SIZE = 16
CITY_LABEL_COLOR = "#b22222"
AX_POS_DOMAIN = [0.08, 0.10, 0.78, 0.84]
AX_POS_GBA = [0.02, 0.10, 0.84, 0.84]
STATION_MARKER_SIZE_DOMAIN = 12
STATION_MARKER_SIZE_GBA = 14
STATION_COLOR = "#7b2cbf"
STATION_ALPHA = 0.60

# Geographic definition used by the Fig4 stability/final-structure cross sections.
VERTCROSS_START = {"lat": 21.8, "lon": 114.2}
VERTCROSS_END = {"lat": 23.3, "lon": 113.1}
VERTCROSS_CITIES = {
    "HK": {"lat": 22.31, "lon": 114.17},
    "SZ": {"lat": 22.54, "lon": 114.06},
    "GZ": {"lat": 23.13, "lon": 113.26},
}

CITY_ABBREV = {
    "肇庆市": {"label": "ZQ", "dx": -0.05, "dy": 0.05, "ha": "center"},
    "广州市": {"label": "GZ", "dx": 0.00, "dy": 0.06, "ha": "center"},
    "惠州市": {"label": "HZ", "dx": -0.02, "dy": 0.07, "ha": "center"},
    "佛山市": {"label": "FS", "dx": -0.02, "dy": 0.02, "ha": "center"},
    "东莞市": {"label": "DG", "dx": 0.04, "dy": 0.02, "ha": "center"},
    "深圳市": {"label": "SZ", "dx": 0.05, "dy": -0.02, "ha": "center"},
    "江门市": {"label": "JM", "dx": -0.03, "dy": -0.03, "ha": "center"},
    "中山市": {"label": "ZS", "dx": 0.00, "dy": -0.04, "ha": "center"},
    "珠海市": {"label": "ZH", "dx": 0.02, "dy": -0.03, "ha": "center"},
    "香港特别行政区": {"label": "HK", "dx": 0.24, "dy": -0.02, "ha": "left"},
    "澳门特别行政区": {"label": "MO", "dx": 0.12, "dy": -0.10, "ha": "left"},
}

apply_manuscript_style()
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in intersects",
    category=RuntimeWarning,
)


def extract_station_mapping(script_path: Path) -> dict[str, str]:
    module = ast.parse(script_path.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "STATION_MAPPING":
                    return ast.literal_eval(node.value)
    raise ValueError(f"STATION_MAPPING not found in {script_path}")


def get_domain_bounds(wrf_path: str) -> tuple[float, float, float, float]:
    with Dataset(wrf_path) as ncfile:
        lat_np = ncfile.variables["XLAT"][0, :, :]
        lon_np = ncfile.variables["XLONG"][0, :, :]
    return (
        float(lon_np.min()),
        float(lon_np.max()),
        float(lat_np.min()),
        float(lat_np.max()),
    )


def load_prd_station_points() -> pd.DataFrame:
    if STATION_LIST_XLSX is None or not STATION_LIST_XLSX.exists():
        raise FileNotFoundError(
            "Station list workbook not found. Set 'station_list_xlsx' in config/paths.local.json."
        )
    station_mapping = extract_station_mapping(STATION_MAPPING_SCRIPT)
    df = pd.read_excel(STATION_LIST_XLSX)
    df["监测点编码"] = df["监测点编码"].astype(str).str.strip()
    df = df.rename(
        columns={
            "监测点编码": "station_id",
            "监测点名称": "station_name",
            "城市": "city",
            "经度": "lon",
            "纬度": "lat",
        }
    )
    df = df[df["station_id"].isin(station_mapping)].copy()
    df["city_cn_project"] = df["station_id"].map(station_mapping)
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df = df.dropna(subset=["lon", "lat"]).drop_duplicates(subset=["station_id"]).sort_values(["city_cn_project", "station_id"])
    return df


def load_city_records() -> list:
    if CITY_SHP is None or not CITY_SHP.exists():
        raise FileNotFoundError(
            "City shapefile not found. Set 'city_shp' in config/paths.local.json."
        )
    records = []
    for rec in shapereader.Reader(str(CITY_SHP)).records():
        city_name = rec.attributes["ct_name"]
        if city_name in CITY_ABBREV:
            records.append(rec)
    return records


def style_geo_ticks(
    ax: plt.Axes,
    *,
    xticks: list[float],
    yticks: list[float],
    lat_decimals: int = 1,
    y_on_right: bool = False,
) -> None:
    ax.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax.set_yticks(yticks, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f", degree_symbol="°"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=f".{lat_decimals}f", degree_symbol="°"))
    ax.tick_params(axis="x", labelsize=LABEL_SIZE, length=5, width=1.0, pad=4)
    if y_on_right:
        ax.yaxis.tick_right()
        ax.tick_params(axis="y", labelsize=LABEL_SIZE, length=5, width=1.0, pad=6, labelright=True, labelleft=False)
    else:
        ax.tick_params(axis="y", labelsize=LABEL_SIZE, length=5, width=1.0, pad=4, labelright=False, labelleft=True)


def add_domain_boxes(ax: plt.Axes, d01_bounds: tuple[float, float, float, float], d02_bounds: tuple[float, float, float, float]) -> None:
    d01_lon_min, d01_lon_max, d01_lat_min, d01_lat_max = d01_bounds
    d02_lon_min, d02_lon_max, d02_lat_min, d02_lat_max = d02_bounds

    ax.add_patch(
        Rectangle(
            (d01_lon_min, d01_lat_min),
            d01_lon_max - d01_lon_min,
            d01_lat_max - d01_lat_min,
            facecolor="none",
            edgecolor="black",
            linewidth=1.8,
            transform=ccrs.PlateCarree(),
            zorder=4,
        )
    )
    ax.add_patch(
        Rectangle(
            (d02_lon_min, d02_lat_min),
            d02_lon_max - d02_lon_min,
            d02_lat_max - d02_lat_min,
            facecolor="none",
            edgecolor="black",
            linewidth=1.8,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )
    )

    ax.text(
        d01_lon_max - 0.5,
        d01_lat_max - 0.5,
        "d01",
        transform=ccrs.PlateCarree(),
        fontsize=LABEL_SIZE,
        color="black",
        ha="right",
        va="top",
        zorder=6,
    )
    ax.text(
        d02_lon_max - 0.2,
        d02_lat_min + 0.2,
        "d02",
        transform=ccrs.PlateCarree(),
        fontsize=LABEL_SIZE,
        color="black",
        ha="right",
        va="bottom",
        zorder=6,
    )


def plot_large_domain_with_stations(
    d01_bounds: tuple[float, float, float, float],
    d02_bounds: tuple[float, float, float, float],
    stations_df: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=COMMON_FIGSIZE)
    ax = fig.add_axes(AX_POS_DOMAIN, projection=ccrs.PlateCarree())
    ax.set_aspect("auto")
    ax.set_extent([90, 140, 0, 35], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#cfe7f7", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f7f7f7", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="black", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.8, edgecolor="black", zorder=2)
    ax.gridlines(draw_labels=False, linewidth=0.45, color="0.2", alpha=0.20, linestyle="--")
    style_geo_ticks(ax, xticks=[90, 100, 110, 120, 130, 140], yticks=[0, 10, 20, 30], lat_decimals=0)
    add_domain_boxes(ax, d01_bounds, d02_bounds)

    ax.scatter(
        stations_df["lon"],
        stations_df["lat"],
        transform=ccrs.PlateCarree(),
        s=STATION_MARKER_SIZE_DOMAIN,
        c=STATION_COLOR,
        alpha=STATION_ALPHA,
        edgecolors="none",
        zorder=7,
    )

    png_path, pdf_path = save_figure(fig, OUTPUT_D01_STATIONS, dpi=300, tight=False)
    print(f"Figure saved: {png_path}")
    print(f"Figure saved: {pdf_path}")


def plot_gba_boundaries_with_stations(records: list, stations_df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=COMMON_FIGSIZE)
    ax = fig.add_axes(AX_POS_GBA, projection=ccrs.PlateCarree())
    ax.set_aspect("auto")
    ax.set_extent([111.15, 115.70, 21.05, 24.55], crs=ccrs.PlateCarree())
    style_geo_ticks(
        ax,
        xticks=[112, 113, 114, 115],
        yticks=[21.5, 22.5, 23.5, 24.5],
        lat_decimals=1,
        y_on_right=True,
    )

    for rec in records:
        geom = rec.geometry
        ax.add_geometries(
            [geom],
            crs=ccrs.PlateCarree(),
            facecolor="none",
            edgecolor="black",
            linewidth=0.9,
            zorder=3,
        )

    ax.scatter(
        stations_df["lon"],
        stations_df["lat"],
        transform=ccrs.PlateCarree(),
        s=STATION_MARKER_SIZE_GBA,
        c=STATION_COLOR,
        alpha=STATION_ALPHA,
        edgecolors="none",
        zorder=6,
    )

    png_path, pdf_path = save_figure(fig, OUTPUT_GBA_STATIONS, dpi=300, tight=False)
    print(f"Figure saved: {png_path}")
    print(f"Figure saved: {pdf_path}")


def plot_large_domain_with_vertcross(
    d01_bounds: tuple[float, float, float, float],
    d02_bounds: tuple[float, float, float, float],
) -> None:
    fig = plt.figure(figsize=COMMON_FIGSIZE)
    ax = fig.add_axes(AX_POS_DOMAIN, projection=ccrs.PlateCarree())
    ax.set_aspect("auto")
    ax.set_extent([90, 140, 0, 35], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#cfe7f7", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f7f7f7", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="black", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.8, edgecolor="black", zorder=2)
    ax.gridlines(draw_labels=False, linewidth=0.45, color="0.2", alpha=0.20, linestyle="--")
    style_geo_ticks(ax, xticks=[90, 100, 110, 120, 130, 140], yticks=[0, 10, 20, 30], lat_decimals=0)
    add_domain_boxes(ax, d01_bounds, d02_bounds)

    inset_lon_min, inset_lon_max = 112.8, 114.45
    inset_lat_min, inset_lat_max = 21.7, 23.45
    ax.add_patch(
        Rectangle(
            (inset_lon_min, inset_lat_min),
            inset_lon_max - inset_lon_min,
            inset_lat_max - inset_lat_min,
            facecolor="none",
            edgecolor="#c62828",
            linewidth=1.4,
            transform=ccrs.PlateCarree(),
            zorder=7,
        )
    )

    inset = fig.add_axes([0.58, 0.15, 0.24, 0.24], projection=ccrs.PlateCarree())
    inset.set_aspect("auto")
    inset.set_extent([inset_lon_min, inset_lon_max, inset_lat_min, inset_lat_max], crs=ccrs.PlateCarree())
    inset.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor="#cfe7f7", edgecolor="none", zorder=0)
    inset.add_feature(cfeature.LAND.with_scale("10m"), facecolor="#f7f7f7", edgecolor="none", zorder=0)
    inset.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.6, edgecolor="black", zorder=2)
    inset.add_feature(cfeature.BORDERS.with_scale("10m"), linewidth=0.5, edgecolor="black", zorder=2)
    inset.gridlines(draw_labels=False, linewidth=0.35, color="0.2", alpha=0.18, linestyle="--")
    inset.set_xticks([113, 114], crs=ccrs.PlateCarree())
    inset.set_yticks([22, 23], crs=ccrs.PlateCarree())
    inset.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f", degree_symbol="°"))
    inset.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f", degree_symbol="°"))
    inset.tick_params(axis="both", labelsize=11, length=4, width=0.8, pad=2)

    inset.plot(
        [VERTCROSS_START["lon"], VERTCROSS_END["lon"]],
        [VERTCROSS_START["lat"], VERTCROSS_END["lat"]],
        transform=ccrs.PlateCarree(),
        color="#c62828",
        linewidth=1.8,
        zorder=7,
    )
    inset.scatter(
        [VERTCROSS_START["lon"], VERTCROSS_END["lon"]],
        [VERTCROSS_START["lat"], VERTCROSS_END["lat"]],
        transform=ccrs.PlateCarree(),
        s=18,
        c="#c62828",
        edgecolors="white",
        linewidths=0.4,
        zorder=8,
    )

    label_offsets = {
        "HK": (0.10, -0.03, "left", "top"),
        "SZ": (0.07, 0.04, "left", "bottom"),
        "GZ": (-0.10, 0.05, "right", "bottom"),
    }
    for label, cfg in VERTCROSS_CITIES.items():
        inset.scatter(
            cfg["lon"],
            cfg["lat"],
            transform=ccrs.PlateCarree(),
            s=16,
            c="black",
            zorder=8,
        )
        dx, dy, ha, va = label_offsets[label]
        inset.text(
            cfg["lon"] + dx,
            cfg["lat"] + dy,
            label,
            transform=ccrs.PlateCarree(),
            fontsize=12,
            color="black",
            ha=ha,
            va=va,
            zorder=9,
        )

    inset.text(
        VERTCROSS_START["lon"] + 0.04,
        VERTCROSS_START["lat"] - 0.06,
        "Start",
        transform=ccrs.PlateCarree(),
        fontsize=12,
        color="#c62828",
        ha="left",
        va="top",
        zorder=9,
    )
    inset.text(
        VERTCROSS_END["lon"] - 0.04,
        VERTCROSS_END["lat"] + 0.06,
        "End",
        transform=ccrs.PlateCarree(),
        fontsize=12,
        color="#c62828",
        ha="right",
        va="bottom",
        zorder=9,
    )

    png_path, pdf_path = save_figure(fig, OUTPUT_D01_VERTCROSS, dpi=300, tight=False)
    print(f"Figure saved: {png_path}")
    print(f"Figure saved: {pdf_path}")


def main() -> None:
    d01_bounds = get_domain_bounds(WRF_D01_FILE)
    d02_bounds = get_domain_bounds(WRF_D02_FILE)
    stations_df = load_prd_station_points()
    city_records = load_city_records()

    print(f"Loaded {len(stations_df)} PRD observation sites.")

    plot_large_domain_with_stations(d01_bounds, d02_bounds, stations_df)
    plot_gba_boundaries_with_stations(city_records, stations_df)
    plot_large_domain_with_vertcross(d01_bounds, d02_bounds)


if __name__ == "__main__":
    main()
