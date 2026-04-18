from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import shapefile

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from netCDF4 import Dataset
from wrf import getvar, latlon_coords, smooth2d, to_np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure


WRFOUT = str(PATHS["wrf_d01_file"])
IBTRACS_SHP = PATHS["ibtracs_shp"]
OUT_DIR = ensure_dir(PATHS["results_supplement_root"] / "track_comparison")
OUT_FIG = OUT_DIR / "SI_IBTrACS_vs_WRF_TC_Tracks.png"
OUT_FIG_LEFT = OUT_DIR / "SI_IBTrACS_best_tracks.png"
OUT_FIG_RIGHT = OUT_DIR / "SI_WRF_simulated_tracks.png"

apply_manuscript_style()

MAP_EXTENT = [100, 140, 5, 35]
FIGSIZE = (13.6, 6.8)
FONT_SIZE = 14
PANEL_LABEL_SIZE = 16
MAX_STEP_KM = 250

BEST_TRACK_SPECS = [
    dict(data_name="MITAG", label="Mina", color="tab:blue"),
    dict(data_name="RAGASA", label="RAGASA", color="tab:red"),
    dict(data_name="BUALOI", label="BUALOI", color="tab:green"),
]

WRF_TRACK_SPECS = [
    dict(name="Mina", t0="2025-09-17_18:00:00", t1="2025-09-20_23:00:00", seed=(18.0, 118.0), rdeg=4.0, color="tab:blue"),
    dict(name="Ragasa", t0="2025-09-18_00:00:00", t1="2025-09-25_23:00:00", seed=(17.5, 128.0), rdeg=5.0, color="tab:red"),
    dict(name="BUALOI", t0="2025-09-26_00:00:00", t1="2025-09-27_18:00:00", seed=(13.0, 125.0), rdeg=5.0, color="tab:green"),
]


def to_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d_%H:%M:%S")


BEST_TRACK_WINDOWS = {
    "MITAG": (to_dt("2025-09-17_18:00:00"), to_dt("2025-09-20_23:00:00")),
    "RAGASA": (to_dt("2025-09-18_00:00:00"), to_dt("2025-09-25_23:00:00")),
    "BUALOI": (to_dt("2025-09-26_00:00:00"), to_dt("2025-09-27_18:00:00")),
}


def decode_times_from_Times(nc: Dataset) -> list[str]:
    t = nc.variables["Times"][:]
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
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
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
    for ti in time_indices:
        slp = getvar(wrfin, "slp", timeidx=ti)
        slp_s = smooth2d(slp, 3, cenweight=4)
        lats, lons = latlon_coords(slp_s)
        f = to_np(slp_s)
        la = to_np(lats)
        lo = to_np(lons)

        clat0, clon0 = seed if prev is None else prev
        cur = find_min_in_window(f, la, lo, clat0, clon0, rdeg)
        if cur is None:
            pts.append((np.nan, np.nan))
            continue
        clat, clon, _ = cur
        if prev is not None and haversine_km(prev[0], prev[1], clat, clon) > MAX_STEP_KM:
            pts.append((np.nan, np.nan))
            continue
        pts.append((clat, clon))
        prev = (clat, clon)
    return pts


def style_track_axes(ax: plt.Axes, *, y_on_right: bool = False) -> None:
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#cfe7f7", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f7f7f7", edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="black", zorder=2)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.7, edgecolor="0.2", zorder=2)
    ax.gridlines(draw_labels=False, linewidth=0.4, color="0.25", alpha=0.20, linestyle="--")
    ax.set_xticks([100, 110, 120, 130, 140], crs=ccrs.PlateCarree())
    ax.set_yticks([10, 20, 30], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(number_format=".0f", degree_symbol="°"))
    ax.yaxis.set_major_formatter(LatitudeFormatter(number_format=".0f", degree_symbol="°"))
    if y_on_right:
        ax.yaxis.tick_right()
        ax.tick_params(axis="y", labelright=True, labelleft=False, labelsize=FONT_SIZE, length=5, width=1.0, pad=6)
    else:
        ax.tick_params(axis="y", labelright=False, labelleft=True, labelsize=FONT_SIZE, length=5, width=1.0, pad=4)
    ax.tick_params(axis="x", labelsize=FONT_SIZE, length=5, width=1.0, pad=4)


def plot_track(ax: plt.Axes, lons: list[float], lats: list[float], *, color: str, label: str) -> None:
    if len(lons) < 2 or len(lats) < 2:
        return
    ax.plot(lons, lats, transform=ccrs.PlateCarree(), linewidth=2.4, color=color, label=label, zorder=4)
    ax.scatter(lons, lats, transform=ccrs.PlateCarree(), s=10, color=color, zorder=5)


def load_ibtracs_tracks() -> dict[str, list[tuple[datetime, float, float]]]:
    if IBTRACS_SHP is None or not IBTRACS_SHP.exists():
        raise FileNotFoundError(
            "IBTrACS shapefile not found. Set 'ibtracs_shp' in config/paths.local.json."
        )

    reader = shapefile.Reader(str(IBTRACS_SHP), encoding="utf-8", encodingErrors="ignore")
    fields = [f[0] for f in reader.fields[1:]]
    idx = {k: i for i, k in enumerate(fields)}

    by_name: dict[str, list[tuple[datetime, float, float]]] = defaultdict(list)
    wanted = {spec["data_name"] for spec in BEST_TRACK_SPECS}
    for rec in reader.iterRecords():
        if rec[idx["SEASON"]] != 2025:
            continue
        if rec[idx["BASIN"]] != "WP":
            continue
        if rec[idx["TRACK_TYPE"]] != "PROVISIONAL":
            continue
        name = rec[idx["NAME"]]
        if name not in wanted:
            continue
        by_name[name].append(
            (
                datetime.strptime(rec[idx["ISO_TIME"]], "%Y-%m-%d %H:%M:%S"),
                float(rec[idx["LAT"]]),
                float(rec[idx["LON"]]),
            )
        )

    for name in by_name:
        rows = sorted(by_name[name], key=lambda row: row[0])
        t0, t1 = BEST_TRACK_WINDOWS[name]
        rows = [row for row in rows if t0 <= row[0] <= t1]
        by_name[name] = rows
    return by_name


def plot_best_tracks(ax: plt.Axes, tracks: dict[str, list[tuple[datetime, float, float]]]) -> None:
    style_track_axes(ax, y_on_right=False)
    for spec in BEST_TRACK_SPECS:
        rows = tracks.get(spec["data_name"], [])
        if not rows:
            continue
        lats = [row[1] for row in rows]
        lons = [row[2] for row in rows]
        plot_track(ax, lons, lats, color=spec["color"], label=spec["label"])
    ax.set_title("IBTrACS best tracks", fontsize=FONT_SIZE, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=FONT_SIZE)


def plot_wrf_tracks(ax: plt.Axes) -> None:
    style_track_axes(ax, y_on_right=True)
    nc = Dataset(WRFOUT)
    wrfin = [nc]
    times_str = decode_times_from_Times(nc)
    times_dt = [to_dt(s) for s in times_str]
    try:
        for spec in WRF_TRACK_SPECS:
            t0, t1 = to_dt(spec["t0"]), to_dt(spec["t1"])
            indices = [i for i, tt in enumerate(times_dt) if t0 <= tt <= t1]
            if len(indices) < 2:
                continue
            pts = track_storm(wrfin, indices, spec["seed"], spec["rdeg"])
            lats = [p[0] for p in pts]
            lons = [p[1] for p in pts]
            ok = np.isfinite(lats) & np.isfinite(lons)
            valid_idx = np.where(ok)[0]
            if spec["name"].lower() == "ragasa" and valid_idx.size > 0:
                ok[valid_idx[0]] = False
            lons_valid = np.array(lons)[ok].tolist()
            lats_valid = np.array(lats)[ok].tolist()
            plot_track(ax, lons_valid, lats_valid, color=spec["color"], label=spec["name"])
    finally:
        nc.close()
    ax.set_title("WRF-simulated tracks", fontsize=FONT_SIZE, fontweight="bold", pad=8)
    ax.legend(loc="upper left", frameon=False, fontsize=FONT_SIZE)


def build_single_panel_figure(*, mode: str, ibtracs_tracks: dict[str, list[tuple[datetime, float, float]]] | None = None) -> plt.Figure:
    fig = plt.figure(figsize=(7.0, 6.8))
    if mode == "ibtracs":
        ax = fig.add_axes([0.11, 0.12, 0.84, 0.78], projection=ccrs.PlateCarree())
        plot_best_tracks(ax, ibtracs_tracks or {})
    elif mode == "wrf":
        ax = fig.add_axes([0.10, 0.12, 0.81, 0.78], projection=ccrs.PlateCarree())
        plot_wrf_tracks(ax)
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    return fig


def main() -> None:
    ibtracs_tracks = load_ibtracs_tracks()

    fig = plt.figure(figsize=FIGSIZE)
    ax_left = fig.add_axes([0.06, 0.12, 0.40, 0.78], projection=ccrs.PlateCarree())
    ax_right = fig.add_axes([0.54, 0.12, 0.40, 0.78], projection=ccrs.PlateCarree())

    plot_best_tracks(ax_left, ibtracs_tracks)
    plot_wrf_tracks(ax_right)

    fig.text(0.03, 0.94, "a", fontsize=PANEL_LABEL_SIZE, fontweight="bold")
    fig.text(0.51, 0.94, "b", fontsize=PANEL_LABEL_SIZE, fontweight="bold")

    png_path, pdf_path = save_figure(fig, OUT_FIG, dpi=300, tight=False)
    print(f"Figure saved: {png_path}")
    print(f"Figure saved: {pdf_path}")

    fig_left = build_single_panel_figure(mode="ibtracs", ibtracs_tracks=ibtracs_tracks)
    png_path_left, pdf_path_left = save_figure(fig_left, OUT_FIG_LEFT, dpi=300, tight=False)
    print(f"Figure saved: {png_path_left}")
    print(f"Figure saved: {pdf_path_left}")

    fig_right = build_single_panel_figure(mode="wrf")
    png_path_right, pdf_path_right = save_figure(fig_right, OUT_FIG_RIGHT, dpi=300, tight=False)
    print(f"Figure saved: {png_path_right}")
    print(f"Figure saved: {pdf_path_right}")


if __name__ == "__main__":
    main()
