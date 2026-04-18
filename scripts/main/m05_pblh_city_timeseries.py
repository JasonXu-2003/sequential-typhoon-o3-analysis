from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sys

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from wrf import extract_times, getvar, latlon_coords, ll_to_xy, smooth2d, to_np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import MANUSCRIPT_FONT_SIZE, apply_manuscript_style, save_figure


WRF_D02_FILE = str(PATHS["wrf_d02_file"])
WRF_D01_FILE = str(PATHS["wrf_d01_file"])
REGIONAL_OUTPUT_DIR = ensure_dir(PATHS["results_main_root"] / "pblh_o3")
CITY_OUTPUT_DIR = ensure_dir(PATHS["results_main_root"] / "pblh_o3_city_windows")
CITY_WINDOWS_CSV = CITY_OUTPUT_DIR / "city_typhoon_windows.csv"
CITY_WINDOWS_SUMMARY_CSV = CITY_OUTPUT_DIR / "city_typhoon_windows_summary.csv"
CITY_WINDOWS_SUMMARY_MD = CITY_OUTPUT_DIR / "city_typhoon_windows_summary.md"

apply_manuscript_style()

O3_COLOR = "#d62728"
PBLH_COLOR = "#1f77b4"
SHADE_ALPHA = 0.08
CITY_WINDOW_DISTANCE_KM = 900.0
MAX_TRACK_STEP_KM = 250.0
MINA_START_FLOOR_UTC = pd.Timestamp("2025-09-18 08:00")
PBLH_FIGSIZE = (14, 6)
PBLH_FONT_SIZE = 20
PBLH_STORM_LABEL_SIZE = 17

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

DATA_START_UTC = pd.Timestamp("2025-09-17 18:00")
DATA_END_UTC = pd.Timestamp("2025-09-27 18:00")
PLOT_START_UTC = pd.Timestamp("2025-09-17 12:00")
PLOT_END_UTC = pd.Timestamp("2025-09-28 00:00")

REGIONAL_TYPHOON_WINDOWS = [
    ("2025-09-18 08:00", "2025-09-20 04:00", "MINA"),
    ("2025-09-20 14:00", "2025-09-25 06:00", "RAGASA"),
    ("2025-09-27 01:00", "2025-09-27 23:00", "BUALOI"),
]

TRACK_STORMS = [
    {
        "name": "MINA",
        "t0": "2025-09-17_18:00:00",
        "t1": "2025-09-20_23:00:00",
        "seed": (18.0, 118.0),
        "rdeg": 4.0,
    },
    {
        "name": "RAGASA",
        "t0": "2025-09-18_00:00:00",
        "t1": "2025-09-25_23:00:00",
        "seed": (17.5, 128.0),
        "rdeg": 5.0,
    },
    {
        "name": "BUALOI",
        "t0": "2025-09-26_00:00:00",
        "t1": "2025-09-27_18:00:00",
        "seed": (13.0, 125.0),
        "rdeg": 5.0,
    },
]


def nice_upper_limit(value: float, step: float) -> float:
    return float(step * np.ceil(float(value) / step))


def to_dt(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%d_%H:%M:%S")


def decode_times_from_times(nc: Dataset) -> list[str]:
    times = nc.variables["Times"][:]
    decoded: list[str] = []
    for i in range(times.shape[0]):
        row = times[i]
        if row.dtype.kind in ("S", "U"):
            if row.dtype.kind == "S":
                decoded.append(b"".join(row).decode("utf-8").strip())
            else:
                decoded.append("".join(row).strip())
        else:
            decoded.append(bytes(row).decode("utf-8").strip())
    return decoded


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    lat1, lon1, lat2, lon2 = map(np.deg2rad, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * radius * np.arcsin(np.sqrt(a)))


def find_min_in_window(
    field2d: np.ndarray,
    lats2d: np.ndarray,
    lons2d: np.ndarray,
    center_lat: float,
    center_lon: float,
    rdeg: float,
) -> tuple[float, float, float] | None:
    latmin, latmax = center_lat - rdeg, center_lat + rdeg
    lonmin, lonmax = center_lon - rdeg, center_lon + rdeg
    mask = (lats2d >= latmin) & (lats2d <= latmax) & (lons2d >= lonmin) & (lons2d <= lonmax)
    field = np.where(mask & np.isfinite(field2d), field2d, np.inf)
    if np.all(np.isinf(field)):
        return None
    j, i = np.unravel_index(np.argmin(field), field.shape)
    return float(lats2d[j, i]), float(lons2d[j, i]), float(field[j, i])


def track_storm(
    wrfin: list[Dataset],
    time_indices: list[int],
    seed: tuple[float, float],
    rdeg: float,
) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    previous: tuple[float, float] | None = None

    for time_index in time_indices:
        slp = getvar(wrfin, "slp", timeidx=time_index)
        slp_smooth = smooth2d(slp, 3, cenweight=4)
        lats, lons = latlon_coords(slp_smooth)

        field = to_np(slp_smooth)
        lat_values = to_np(lats)
        lon_values = to_np(lons)

        center_lat, center_lon = seed if previous is None else previous
        current = find_min_in_window(field, lat_values, lon_values, center_lat, center_lon, rdeg)
        if current is None:
            points.append((np.nan, np.nan))
            continue

        lat, lon, _ = current
        if previous is not None and haversine_km(previous[0], previous[1], lat, lon) > MAX_TRACK_STEP_KM:
            points.append((np.nan, np.nan))
            continue

        points.append((lat, lon))
        previous = (lat, lon)

    return points


def compute_city_typhoon_windows() -> tuple[dict[str, list[tuple[str, str, str]]], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    windows_by_city: dict[str, list[tuple[str, str, str]]] = {city: [] for city in CITIES}

    with Dataset(WRF_D01_FILE) as nc:
        wrfin = [nc]
        time_strings = decode_times_from_times(nc)
        time_values = [to_dt(value) for value in time_strings]

        tracks: dict[str, list[tuple[datetime, float, float]]] = {}
        for storm in TRACK_STORMS:
            idx = [i for i, ts in enumerate(time_values) if to_dt(storm["t0"]) <= ts <= to_dt(storm["t1"])]
            points = track_storm(wrfin, idx, storm["seed"], storm["rdeg"])
            tracks[storm["name"]] = [
                (time_values[i], lat, lon)
                for i, (lat, lon) in zip(idx, points)
                if np.isfinite(lat) and np.isfinite(lon)
            ]

        for city_name, coords in CITIES.items():
            city_windows: list[tuple[str, str, str]] = []
            for storm in TRACK_STORMS:
                storm_name = storm["name"]
                track_points = tracks[storm_name]
                if storm_name == "MINA":
                    eligible_track_points = [
                        point for point in track_points if pd.Timestamp(point[0]) >= MINA_START_FLOOR_UTC
                    ]
                else:
                    eligible_track_points = track_points

                distances = [
                    haversine_km(coords["lat"], coords["lon"], lat, lon)
                    for _, lat, lon in eligible_track_points
                ]
                min_index = int(np.argmin(distances))
                min_distance = float(distances[min_index])
                times_within = [
                    eligible_track_points[i][0]
                    for i, distance in enumerate(distances)
                    if distance <= CITY_WINDOW_DISTANCE_KM
                ]

                if times_within:
                    start_time = pd.Timestamp(times_within[0]).strftime("%Y-%m-%d %H:%M")
                    end_time = pd.Timestamp(times_within[-1]).strftime("%Y-%m-%d %H:%M")
                    city_windows.append((start_time, end_time, storm_name))
                else:
                    start_time = None
                    end_time = None

                rows.append(
                    {
                        "city": city_name,
                        "storm": storm_name,
                        "distance_threshold_km": CITY_WINDOW_DISTANCE_KM,
                        "start_utc": start_time,
                        "end_utc": end_time,
                        "min_distance_km": round(min_distance, 1),
                        "closest_time_utc": pd.Timestamp(eligible_track_points[min_index][0]).strftime("%Y-%m-%d %H:%M"),
                    }
                )

            city_windows.sort(key=lambda item: item[0])
            windows_by_city[city_name] = city_windows

    windows_df = pd.DataFrame(rows)
    windows_df.to_csv(CITY_WINDOWS_CSV, index=False)
    return windows_by_city, windows_df


def build_city_windows_summary(windows_df: pd.DataFrame) -> pd.DataFrame:
    summary_rows: list[dict[str, str]] = []
    for city_name in CITIES:
        city_df = windows_df.loc[windows_df["city"] == city_name].copy()
        row: dict[str, str] = {"city": city_name.replace("_", " ")}
        for storm_name in ["MINA", "RAGASA", "BUALOI"]:
            storm_df = city_df.loc[city_df["storm"] == storm_name]
            if storm_df.empty:
                row[storm_name] = "N/A"
                continue
            start = storm_df.iloc[0]["start_utc"]
            end = storm_df.iloc[0]["end_utc"]
            min_distance = storm_df.iloc[0]["min_distance_km"]
            if pd.isna(start) or pd.isna(end):
                row[storm_name] = f"N/A ({min_distance:.1f} km)"
            else:
                start_fmt = pd.Timestamp(start).strftime("%m-%d %H")
                end_fmt = pd.Timestamp(end).strftime("%m-%d %H")
                row[storm_name] = f"{start_fmt} to {end_fmt} ({min_distance:.1f} km)"
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def write_city_windows_summary_files(summary_df: pd.DataFrame) -> None:
    summary_df.to_csv(CITY_WINDOWS_SUMMARY_CSV, index=False)

    markdown_lines = [
        "City-specific typhoon influence windows derived from simulated d01 storm tracks.",
        "",
        f"Criterion: storm-center distance <= {CITY_WINDOW_DISTANCE_KM:.0f} km.",
        "",
        "| City | MINA | RAGASA | BUALOI |",
        "| --- | --- | --- | --- |",
    ]
    for _, row in summary_df.iterrows():
        markdown_lines.append(
            f"| {row['city']} | {row['MINA']} | {row['RAGASA']} | {row['BUALOI']} |"
        )
    CITY_WINDOWS_SUMMARY_MD.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")


def load_shared_fields(ncfile: Dataset) -> dict[str, np.ndarray | pd.DatetimeIndex]:
    times = pd.to_datetime(extract_times(ncfile, timeidx=None, method="cat"))

    pblh = np.asarray(getvar(ncfile, "PBLH", timeidx=None))
    o3_ppm = np.asarray(getvar(ncfile, "o3", timeidx=None))[:, 0, :, :]
    p = np.asarray(getvar(ncfile, "P", timeidx=None))[:, 0, :, :]
    pb = np.asarray(getvar(ncfile, "PB", timeidx=None))[:, 0, :, :]
    t = np.asarray(getvar(ncfile, "T", timeidx=None))[:, 0, :, :]

    full_p = p + pb
    full_t = (t + 300.0) * ((full_p / 100000.0) ** 0.2854)
    o3_ug = o3_ppm * (48.0 * full_p) / (8.314 * full_t)

    return {"times": times, "pblh": pblh, "o3_ug": o3_ug}


def extract_city_timeseries(
    ncfile: Dataset,
    fields: dict[str, np.ndarray | pd.DatetimeIndex],
    city_name: str,
    city_coords: dict[str, float],
) -> pd.DataFrame | None:
    print(f"[{city_name}] extracting PBLH and surface O3 ...")

    times = fields["times"]
    loc = ll_to_xy(ncfile, city_coords["lat"], city_coords["lon"])
    iy, ix = int(to_np(loc[1])), int(to_np(loc[0]))

    if ix < 0 or ix >= ncfile.dimensions["west_east"].size:
        return None
    if iy < 0 or iy >= ncfile.dimensions["south_north"].size:
        return None

    df = pd.DataFrame(index=times)
    df["PBLH"] = fields["pblh"][:, iy, ix]
    df["O3"] = fields["o3_ug"][:, iy, ix]
    mask = (df.index >= DATA_START_UTC) & (df.index <= DATA_END_UTC)
    return df.loc[mask]


def compute_common_limits(city_series: dict[str, pd.DataFrame]) -> tuple[float, float]:
    max_o3 = max(float(df["O3"].max()) for df in city_series.values())
    max_pblh = max(float(df["PBLH"].max()) for df in city_series.values())
    return nice_upper_limit(max_o3, 20.0), nice_upper_limit(max_pblh, 250.0)


def plot_pblh_o3_timeseries(
    df: pd.DataFrame,
    city_name: str,
    *,
    windows: list[tuple[str, str, str]],
    output_dir: Path,
    o3_upper: float,
    pblh_upper: float,
) -> None:
    fig, ax1 = plt.subplots(figsize=PBLH_FIGSIZE)
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.16, top=0.88)

    for start_str, end_str, label in windows:
        start_time = pd.to_datetime(start_str)
        end_time = pd.to_datetime(end_str)
        ax1.axvspan(start_time, end_time, color="grey", alpha=SHADE_ALPHA, zorder=0)
        midpoint = start_time + (end_time - start_time) / 2
        ax1.text(
            midpoint,
            0.98,
            label,
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=PBLH_STORM_LABEL_SIZE,
            fontweight="bold",
            color="dimgray",
            zorder=1,
        )

    ax1.set_xlim(PLOT_START_UTC, PLOT_END_UTC)
    ax1.set_xlabel("Time (UTC)", fontsize=PBLH_FONT_SIZE)
    ax1.set_ylabel("Surface O3 ($\\mu g/m^3$)", color=O3_COLOR, fontsize=PBLH_FONT_SIZE)
    ax1.set_ylim(-10.0, o3_upper)
    ax1.set_yticks(np.arange(0.0, o3_upper + 0.1, 50.0))
    ax1.tick_params(axis="x", labelsize=PBLH_FONT_SIZE)
    ax1.tick_params(axis="y", colors=O3_COLOR, labelsize=PBLH_FONT_SIZE)
    ax1.spines["left"].set_color(O3_COLOR)
    ax1.plot(df.index, df["O3"], color=O3_COLOR, linewidth=1.6)
    ax1.fill_between(df.index, 0, df["O3"], color=O3_COLOR, alpha=0.10)

    ax2 = ax1.twinx()
    ax2.set_ylabel("PBL Height (m)", color=PBLH_COLOR, fontsize=PBLH_FONT_SIZE)
    ax2.set_ylim(-80.0, pblh_upper)
    ax2.set_yticks(np.arange(0.0, pblh_upper + 0.1, 500.0))
    ax2.tick_params(axis="y", colors=PBLH_COLOR, labelsize=PBLH_FONT_SIZE)
    ax2.spines["right"].set_color(PBLH_COLOR)
    ax2.plot(df.index, df["PBLH"], color=PBLH_COLOR, linewidth=1.6)

    ax1.set_title(
        f"Surface O3 and PBL height in {city_name}",
        fontsize=PBLH_FONT_SIZE,
        fontweight="bold",
        pad=10,
    )
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax1.xaxis.set_minor_locator(mdates.HourLocator(interval=6))
    ax1.grid(True, linestyle=":", alpha=0.6)

    save_path = output_dir / f"Fig6_PBLH_O3_{city_name}.png"
    png_path, pdf_path = save_figure(fig, save_path, dpi=300, tight=False)
    print(f"PBLH figure saved: {png_path}")
    print(f"PBLH figure saved: {pdf_path}")


if __name__ == "__main__":
    try:
        print(f"Reading file: {WRF_D02_FILE}")
        city_typhoon_windows, windows_df = compute_city_typhoon_windows()
        summary_df = build_city_windows_summary(windows_df)
        write_city_windows_summary_files(summary_df)
        print(f"City-specific windows written to: {CITY_WINDOWS_CSV}")
        print(f"City-window summary written to: {CITY_WINDOWS_SUMMARY_CSV}")
        print(f"City-window markdown table written to: {CITY_WINDOWS_SUMMARY_MD}")
        print(windows_df.to_string(index=False))

        with Dataset(WRF_D02_FILE) as ncfile:
            shared_fields = load_shared_fields(ncfile)
            city_series: dict[str, pd.DataFrame] = {}

            for city, coords in CITIES.items():
                df_city = extract_city_timeseries(ncfile, shared_fields, city, coords)
                if df_city is not None and not df_city.empty:
                    city_series[city] = df_city

            o3_upper, pblh_upper = compute_common_limits(city_series)
            print(f"Common O3 upper limit: {o3_upper}")
            print(f"Common PBLH upper limit: {pblh_upper}")

            for city, df_city in city_series.items():
                plot_pblh_o3_timeseries(
                    df_city,
                    city,
                    windows=REGIONAL_TYPHOON_WINDOWS,
                    output_dir=REGIONAL_OUTPUT_DIR,
                    o3_upper=o3_upper,
                    pblh_upper=pblh_upper,
                )
                plot_pblh_o3_timeseries(
                    df_city,
                    city,
                    windows=city_typhoon_windows.get(city, REGIONAL_TYPHOON_WINDOWS),
                    output_dir=CITY_OUTPUT_DIR,
                    o3_upper=o3_upper,
                    pblh_upper=pblh_upper,
                )

    except Exception as exc:
        import traceback

        traceback.print_exc()
        print(f"Error: {exc}")
