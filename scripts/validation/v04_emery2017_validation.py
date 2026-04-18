from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from wrf import ALL_TIMES, cartopy_xlim, cartopy_ylim, get_cartopy, getvar
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError as exc:  # pragma: no cover - environment dependent
    raise ImportError(
        "This validation workflow requires wrf-python and cartopy to be installed."
    ) from exc

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure
from validation_plot_utils import (
    add_right_colorbar,
    build_rmse_band,
    calc_mda8_series,
    finalize_validation_layout,
    grid_map_title,
    grid_timeseries_title,
    grid_timeseries_ylim,
    plot_validation_scatter,
    plot_validation_timeseries,
    regional_series_title,
    scatter_color,
    scatter_title,
    station_series_title,
    station_tag_label,
    station_timeseries_ylim,
)


"""
Independent validation workflow following the recommendations in:

Emery et al. (2017)
"Recommendations on statistics and benchmarks to assess photochemical model performance"

Design notes
------------
1. This script intentionally does not replace the legacy validation scripts.
2. Hourly O3 NMB/NME follow Emery's 40 ppb cutoff recommendation.
   The default local implementation uses 80 ug m-3 as an approximate 40 ppb threshold.
3. Correlation is always evaluated on the full paired sample and is reported with a
   Fisher-z 95% confidence interval.
4. Running 8 h O3 plots are center-aligned for visualization only; MDA8 keeps the
   conventional right-edge 8 h windows before taking the daily maximum.
5. Accumulated precipitation is reconstructed with reset-aware differencing so that
   ERA5 or WRF accumulation resets do not erase high-rainfall periods.
6. Typhoon-aware meteorological validation adds SLP center-track diagnostics and
   key-hour spatial maps beyond the time-mean bias/RMSE products.
"""


apply_manuscript_style()

VALID_START = np.datetime64("2025-09-18T06:00:00")
VALID_END = np.datetime64("2025-09-27T18:00:00")
EDGE_CROP_N = 5
DEFAULT_HOURLY_O3_CUTOFF_UGM3 = 80.0

EMERY_BENCHMARKS = {
    "o3_hourly": {
        "label": "Hourly O3 benchmark from Emery et al. (2017)",
        "NMB_goal": 5.0,
        "NMB_criteria": 15.0,
        "NME_goal": 15.0,
        "NME_criteria": 25.0,
        "R_goal": 0.75,
        "R_criteria": 0.50,
    },
    "o3_mda8": {
        "label": "MDA8 O3 benchmark from Emery et al. (2017)",
        "NMB_goal": 5.0,
        "NMB_criteria": 15.0,
        "NME_goal": 15.0,
        "NME_criteria": 25.0,
        "R_goal": 0.75,
        "R_criteria": 0.50,
    },
}

OBS_RENAME = {
    "O3": "o3",
    "NO2": "no2",
    "SO2": "so2",
    "CO": "co",
    "PM10": "PM10",
    "PM2.5": "PM2_5_DRY",
}

METRIC_COLUMNS = [
    "variable",
    "Benchmark_Profile",
    "Benchmark_Label",
    "N_All",
    "N_For_NMB_NME",
    "NMB_NME_Cutoff_ugm3",
    "MeanObs",
    "MeanMod",
    "Bias",
    "RMSE",
    "NMB",
    "NME",
    "IOA",
    "R",
    "R2",
    "R_p_value",
    "R_CI_lower",
    "R_CI_upper",
    "Benchmark_NMB_Goal",
    "Benchmark_NMB_Criteria",
    "Benchmark_NME_Goal",
    "Benchmark_NME_Criteria",
    "Benchmark_R_Goal",
    "Benchmark_R_Criteria",
    "Meets_Emery_Goal",
    "Meets_Emery_Criteria",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an Emery-style validation workflow for WRF-Chem typhoon simulations."
    )
    parser.add_argument(
        "--domain",
        choices=["d01", "d02", "both"],
        default="both",
        help="Grid domains to validate against ERA5.",
    )
    parser.add_argument(
        "--skip-grid",
        action="store_true",
        help="Skip WRF-vs-ERA5 grid validation.",
    )
    parser.add_argument(
        "--skip-station",
        action="store_true",
        help="Skip WRF-vs-station O3 validation.",
    )
    parser.add_argument(
        "--hourly-o3-cutoff-ugm3",
        type=float,
        default=DEFAULT_HOURLY_O3_CUTOFF_UGM3,
        help="Approximate 40 ppb O3 cutoff used for hourly NMB/NME (default: 80 ug m-3).",
    )
    parser.add_argument(
        "--key-hour-count",
        type=int,
        default=4,
        help="Number of key typhoon hours to map using SLP fields.",
    )
    parser.add_argument(
        "--key-hour-min-gap-hours",
        type=float,
        default=6.0,
        help="Minimum temporal spacing between automatically selected key typhoon hours.",
    )
    parser.add_argument(
        "--wrf-d01-path",
        type=str,
        default=None,
        help="Override the default WRF d01 file path.",
    )
    parser.add_argument(
        "--wrf-d02-path",
        type=str,
        default=None,
        help="Override the default WRF d02 file path.",
    )
    parser.add_argument(
        "--era5-d01-path",
        type=str,
        default=None,
        help="Override the default ERA5-on-WRF d01 file path.",
    )
    parser.add_argument(
        "--era5-d02-path",
        type=str,
        default=None,
        help="Override the default ERA5-on-WRF d02 file path.",
    )
    parser.add_argument(
        "--station-wrf-dir",
        type=str,
        default=None,
        help="Override the default WRF station extraction directory.",
    )
    parser.add_argument(
        "--obs-dir",
        type=str,
        default=None,
        help="Override the default observation directory.",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help="Optional suffix for the output directory name.",
    )
    return parser.parse_args()


def to_datetime64_from_wrf_times(times_da) -> np.ndarray:
    values = np.asarray(times_da)
    text = np.array([str(item).replace("_", "T") for item in values], dtype="datetime64[ns]")
    return text


def align_by_common_time(wrf_ds: xr.Dataset, era_ds: xr.Dataset) -> tuple[xr.Dataset, xr.Dataset]:
    wrf_time = wrf_ds["time"].values.astype("datetime64[ns]")
    era_time = era_ds["time"].values.astype("datetime64[ns]")
    common = np.intersect1d(wrf_time, era_time)
    if common.size == 0:
        raise RuntimeError("No overlapping times between the two datasets.")
    return wrf_ds.sel(time=common), era_ds.sel(time=common)


def make_dt_hours(time_coord: xr.DataArray) -> xr.DataArray:
    dt = (time_coord.diff("time") / np.timedelta64(1, "h")).astype(float).values
    return xr.DataArray(
        dt,
        coords={"time": time_coord.isel(time=slice(1, None)).values},
        dims=("time",),
    )


def infer_precip_is_accumulated(data: xr.DataArray) -> bool:
    if "time" not in data.dims or data.sizes["time"] < 3:
        return False

    spatial_dims = [dim for dim in data.dims if dim != "time"]
    if len(spatial_dims) < 2:
        return False

    y_dim, x_dim = spatial_dims[:2]
    y_size = data.sizes[y_dim]
    x_size = data.sizes[x_dim]
    sample_points = {
        (y_size // 2, x_size // 2),
        (y_size // 4, x_size // 4),
        (y_size // 4, 3 * x_size // 4),
        (3 * y_size // 4, x_size // 4),
        (3 * y_size // 4, 3 * x_size // 4),
    }

    monotonic_ratios = []
    for y_idx, x_idx in sample_points:
        series = data.isel({y_dim: y_idx, x_dim: x_idx})
        diffs = np.asarray(series.diff("time").values, dtype=float)
        finite = np.isfinite(diffs)
        if not np.any(finite):
            continue
        monotonic_ratios.append(float(np.mean(diffs[finite] >= -1.0e-8)))

    if not monotonic_ratios:
        return False

    return float(np.median(monotonic_ratios)) > 0.95


def accumulated_to_hourly_rate(accumulated: xr.DataArray) -> xr.DataArray:
    dt_hours = make_dt_hours(accumulated["time"])
    diff = accumulated.diff("time")
    reset_values = accumulated.isel(time=slice(1, None))
    step = xr.where(diff < 0, reset_values, diff)
    step = xr.where(step < 0, np.nan, step)
    return step / dt_hours


def direct_precip_to_rate(step_total: xr.DataArray) -> xr.DataArray:
    dt_hours = make_dt_hours(step_total["time"])
    if dt_hours.size == 0:
        return step_total

    median_dt = float(np.nanmedian(dt_hours.values))
    if not np.isfinite(median_dt) or median_dt <= 0:
        median_dt = 1.0
    return step_total / median_dt


def derive_precip_rate(precip_mm: xr.DataArray) -> tuple[xr.DataArray, str]:
    if infer_precip_is_accumulated(precip_mm):
        return accumulated_to_hourly_rate(precip_mm), "accumulated_reset_aware"
    return direct_precip_to_rate(precip_mm), "step_total"


def calc_centered_running_8h(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.rolling("8h", min_periods=6, center=True).mean().dropna()


def empty_metric_row() -> dict[str, float | str]:
    return {column: np.nan for column in METRIC_COLUMNS if column != "variable"}


def compute_pearson_with_ci(mod: np.ndarray, obs: np.ndarray) -> tuple[float, float, float, float]:
    if mod.size < 2:
        return np.nan, np.nan, np.nan, np.nan
    if float(np.nanstd(mod)) <= 1.0e-12 or float(np.nanstd(obs)) <= 1.0e-12:
        return np.nan, np.nan, np.nan, np.nan

    r_value, p_value = stats.pearsonr(mod, obs)
    if not np.isfinite(r_value) or mod.size <= 3:
        return float(r_value), float(p_value), np.nan, np.nan

    clipped_r = float(np.clip(r_value, -0.999999, 0.999999))
    z_value = np.arctanh(clipped_r)
    z_se = 1.0 / math.sqrt(mod.size - 3)
    z_crit = stats.norm.ppf(0.975)
    ci_lower = np.tanh(z_value - z_crit * z_se)
    ci_upper = np.tanh(z_value + z_crit * z_se)
    return float(r_value), float(p_value), float(ci_lower), float(ci_upper)


def apply_emery_benchmarks(metrics: dict[str, float | str], profile: str | None) -> None:
    if profile is None or profile not in EMERY_BENCHMARKS:
        metrics["Benchmark_Profile"] = np.nan
        metrics["Benchmark_Label"] = np.nan
        return

    benchmark = EMERY_BENCHMARKS[profile]
    metrics["Benchmark_Profile"] = profile
    metrics["Benchmark_Label"] = benchmark["label"]
    metrics["Benchmark_NMB_Goal"] = benchmark["NMB_goal"]
    metrics["Benchmark_NMB_Criteria"] = benchmark["NMB_criteria"]
    metrics["Benchmark_NME_Goal"] = benchmark["NME_goal"]
    metrics["Benchmark_NME_Criteria"] = benchmark["NME_criteria"]
    metrics["Benchmark_R_Goal"] = benchmark["R_goal"]
    metrics["Benchmark_R_Criteria"] = benchmark["R_criteria"]

    if all(np.isfinite(metrics[key]) for key in ["NMB", "NME", "R"]):
        goal_met = (
            abs(metrics["NMB"]) <= benchmark["NMB_goal"]
            and metrics["NME"] <= benchmark["NME_goal"]
            and metrics["R"] >= benchmark["R_goal"]
        )
        criteria_met = (
            abs(metrics["NMB"]) <= benchmark["NMB_criteria"]
            and metrics["NME"] <= benchmark["NME_criteria"]
            and metrics["R"] >= benchmark["R_criteria"]
        )
        metrics["Meets_Emery_Goal"] = bool(goal_met)
        metrics["Meets_Emery_Criteria"] = bool(criteria_met)


def calc_emery_metrics(
    mod,
    obs,
    *,
    nmb_nme_cutoff: float | None = None,
    benchmark_profile: str | None = None,
) -> dict[str, float | str]:
    metrics = empty_metric_row()

    model = np.asarray(mod, dtype=float).reshape(-1)
    observed = np.asarray(obs, dtype=float).reshape(-1)
    mask = np.isfinite(model) & np.isfinite(observed)
    model = model[mask]
    observed = observed[mask]

    metrics["N_All"] = int(model.size)
    if model.size:
        metrics["MeanObs"] = float(np.mean(observed))
        metrics["MeanMod"] = float(np.mean(model))

    if model.size >= 2:
        diff = model - observed
        mean_obs = float(np.mean(observed))
        metrics["Bias"] = float(np.mean(diff))
        metrics["RMSE"] = float(np.sqrt(np.mean(diff ** 2)))

        numerator = np.sum(diff ** 2)
        denominator = np.sum((np.abs(model - mean_obs) + np.abs(observed - mean_obs)) ** 2)
        if denominator > 1.0e-12:
            metrics["IOA"] = float(1.0 - numerator / denominator)

        r_value, p_value, ci_lower, ci_upper = compute_pearson_with_ci(model, observed)
        metrics["R"] = r_value
        metrics["R2"] = r_value ** 2 if np.isfinite(r_value) else np.nan
        metrics["R_p_value"] = p_value
        metrics["R_CI_lower"] = ci_lower
        metrics["R_CI_upper"] = ci_upper

    if nmb_nme_cutoff is not None:
        cutoff_mask = observed >= float(nmb_nme_cutoff)
        nm_model = model[cutoff_mask]
        nm_observed = observed[cutoff_mask]
        metrics["NMB_NME_Cutoff_ugm3"] = float(nmb_nme_cutoff)
    else:
        nm_model = model
        nm_observed = observed

    metrics["N_For_NMB_NME"] = int(nm_model.size)
    if nm_model.size > 0:
        sum_obs = float(np.sum(nm_observed))
        if abs(sum_obs) > 1.0e-12:
            nm_diff = nm_model - nm_observed
            metrics["NMB"] = float(np.sum(nm_diff) / sum_obs * 100.0)
            metrics["NME"] = float(np.sum(np.abs(nm_diff)) / sum_obs * 100.0)

    apply_emery_benchmarks(metrics, benchmark_profile)
    return metrics


def metrics_to_dataframe(rows: list[dict[str, float | str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for column in METRIC_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
    return df[METRIC_COLUMNS]


def format_stats_text(metrics: dict[str, float | str]) -> str:
    if not np.isfinite(metrics.get("R", np.nan)):
        return "R = NA"

    text = [f"R = {metrics['R']:.2f}"]
    if np.isfinite(metrics.get("R_CI_lower", np.nan)) and np.isfinite(metrics.get("R_CI_upper", np.nan)):
        text.append(f"95% CI = [{metrics['R_CI_lower']:.2f}, {metrics['R_CI_upper']:.2f}]")
    if np.isfinite(metrics.get("NMB", np.nan)):
        text.append(f"NMB = {metrics['NMB']:.1f}%")
    if np.isfinite(metrics.get("NME", np.nan)):
        text.append(f"NME = {metrics['NME']:.1f}%")
    return "\n".join(text)


def haversine_km(lon1, lat1, lon2, lat2) -> float:
    radius_km = 6371.0
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * radius_km * np.arcsin(np.sqrt(a)))


def extract_slp_centers(
    slp_field: xr.DataArray,
    lat2d: np.ndarray,
    lon2d: np.ndarray,
    *,
    label: str,
    edge_crop_n: int = EDGE_CROP_N,
) -> pd.DataFrame:
    rows = []
    for time_value in slp_field["time"].values:
        field = np.asarray(slp_field.sel(time=time_value).values, dtype=float)
        if edge_crop_n > 0:
            core = field[edge_crop_n:-edge_crop_n, edge_crop_n:-edge_crop_n]
            row_idx, col_idx = np.unravel_index(np.nanargmin(core), core.shape)
            row_idx += edge_crop_n
            col_idx += edge_crop_n
        else:
            row_idx, col_idx = np.unravel_index(np.nanargmin(field), field.shape)

        rows.append(
            {
                "time": pd.Timestamp(time_value),
                f"{label}_slp_hpa": float(field[row_idx, col_idx]),
                f"{label}_lat": float(lat2d[row_idx, col_idx]),
                f"{label}_lon": float(lon2d[row_idx, col_idx]),
                f"{label}_j": int(row_idx),
                f"{label}_i": int(col_idx),
            }
        )
    return pd.DataFrame(rows)


def select_key_times(
    center_df: pd.DataFrame,
    *,
    count: int,
    min_gap_hours: float,
) -> list[pd.Timestamp]:
    if center_df.empty:
        return []

    selected: list[pd.Timestamp] = []
    sorted_df = center_df.sort_values("era5_slp_hpa", ascending=True)
    min_gap = pd.Timedelta(hours=min_gap_hours)

    for _, row in sorted_df.iterrows():
        candidate = pd.Timestamp(row["time"])
        if all(abs(candidate - existing) >= min_gap for existing in selected):
            selected.append(candidate)
        if len(selected) >= count:
            break

    return sorted(selected)


def write_method_summary(out_root: Path, hourly_cutoff_ugm3: float) -> None:
    summary = f"""Emery-style validation configuration
================================
Reference:
  Emery et al. (2017), Recommendations on statistics and benchmarks to assess photochemical model performance

Implemented choices in this workflow:
  - Hourly O3 NMB/NME use a cutoff of {hourly_cutoff_ugm3:.1f} ug m-3 (approx. 40 ppb).
  - Hourly O3 correlation uses the full paired sample (no cutoff), following Emery's recommendation.
  - MDA8 O3 statistics use no cutoff.
  - Pearson correlation is reported with p value and a Fisher-z 95% confidence interval.
  - Running 8 h O3 plots use center=True for visual alignment only.
  - MDA8 uses the conventional right-edge 8 h rolling window before the daily maximum is taken.
  - WRF and ERA5 precipitation are reconstructed with reset-aware differencing if the series is cumulative.
  - Typhoon-aware meteorological diagnostics include SLP center-track bias and key-hour SLP maps.
"""
    (out_root / "method_summary.txt").write_text(summary, encoding="utf-8")


def infer_output_tag(args: argparse.Namespace) -> str | None:
    if args.output_tag:
        return args.output_tag

    candidate = args.wrf_d01_path or args.wrf_d02_path or args.station_wrf_dir
    if candidate:
        return Path(candidate).parent.name if Path(candidate).is_file() else Path(candidate).name
    return None


def sanitize_tag(tag: str | None) -> str | None:
    if tag is None:
        return None
    sanitized = re.sub(r"[^0-9A-Za-z._-]+", "_", tag.strip())
    return sanitized or None


def build_run_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "wrf_d01": Path(args.wrf_d01_path) if args.wrf_d01_path else Path(PATHS["wrf_d01_file"]),
        "wrf_d02": Path(args.wrf_d02_path) if args.wrf_d02_path else Path(PATHS["wrf_d02_file"]),
        "era5_d01": Path(args.era5_d01_path) if args.era5_d01_path else Path(PATHS["era5_on_wrf_d01"]),
        "era5_d02": Path(args.era5_d02_path) if args.era5_d02_path else Path(PATHS["era5_on_wrf_d02"]),
        "station_wrf_dir": Path(args.station_wrf_dir) if args.station_wrf_dir else Path(PATHS["wrf_station_prd_dir"]),
        "obs_dir": Path(args.obs_dir) if args.obs_dir else Path(PATHS["obs_prd_utc_dir"]),
    }


def write_input_summary(out_root: Path, run_paths: dict[str, Path]) -> None:
    lines = [
        "Input paths used for this validation run",
        "=======================================",
        f"WRF d01: {run_paths['wrf_d01']}",
        f"WRF d02: {run_paths['wrf_d02']}",
        f"ERA5 on WRF d01: {run_paths['era5_d01']}",
        f"ERA5 on WRF d02: {run_paths['era5_d02']}",
        f"WRF station directory: {run_paths['station_wrf_dir']}",
        f"Observation directory: {run_paths['obs_dir']}",
    ]
    (out_root / "input_paths.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_ts_plot(
    out_path: Path,
    times,
    model_values,
    reference_values,
    *,
    model_label: str,
    reference_label: str,
    ylabel: str,
    title: str,
    ylim=None,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    plot_validation_timeseries(
        ax,
        times,
        model_values,
        reference_values,
        model_label=model_label,
        reference_label=reference_label,
        ylabel=ylabel,
        title=title,
        xlabel="Time (UTC)",
        ylim=ylim,
    )
    finalize_validation_layout(fig, kind="timeseries")
    save_figure(fig, out_path, dpi=300, tight=False)

    lower_bound = 0.0 if ylabel in {"m/s", "mm/h"} else None
    model_lower, model_upper, _ = build_rmse_band(
        np.asarray(model_values, dtype=float),
        np.asarray(reference_values, dtype=float),
        lower_bound=lower_bound,
    )
    fig_ci, ax_ci = plt.subplots(figsize=(9, 4.5))
    plot_validation_timeseries(
        ax_ci,
        times,
        model_values,
        reference_values,
        model_label=model_label,
        reference_label=reference_label,
        ylabel=ylabel,
        title=title,
        xlabel="Time (UTC)",
        model_lower=model_lower,
        model_upper=model_upper,
        ylim=ylim,
    )
    finalize_validation_layout(fig_ci, kind="timeseries")
    save_figure(fig_ci, out_path.with_name(out_path.stem + "_CI.png"), dpi=300, tight=False)


def plot_map_wrf_projection(
    out_path: Path,
    lon2d,
    lat2d,
    field2d,
    projection_reference,
    *,
    title: str,
    colorbar_label: str,
    cmap: str,
    vmin=None,
    vmax=None,
) -> None:
    wrf_proj = get_cartopy(projection_reference)
    fig = plt.figure(figsize=(8.5, 8.5))
    ax = plt.axes(projection=wrf_proj)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
    ax.set_xlim(cartopy_xlim(projection_reference))
    ax.set_ylim(cartopy_ylim(projection_reference))

    plot_values = np.asarray(field2d, dtype=float)
    if cmap == "RdBu_r" and vmin is None and vmax is None:
        max_abs = np.nanmax(np.abs(plot_values))
        if np.isfinite(max_abs) and max_abs > 0:
            vmin = -max_abs
            vmax = max_abs

    mesh = ax.pcolormesh(
        lon2d,
        lat2d,
        plot_values,
        transform=ccrs.PlateCarree(),
        shading="auto",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=16, pad=12)
    add_outside_map_ticks(ax)
    add_right_colorbar(fig, ax, mesh, label=colorbar_label)
    save_figure(fig, out_path, dpi=300)


def plot_slp_center_track(
    out_path: Path,
    lon2d,
    lat2d,
    projection_reference,
    track_df: pd.DataFrame,
    *,
    domain_name: str,
) -> None:
    wrf_proj = get_cartopy(projection_reference)
    fig = plt.figure(figsize=(8.5, 8.5))
    ax = plt.axes(projection=wrf_proj)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)
    ax.set_xlim(cartopy_xlim(projection_reference))
    ax.set_ylim(cartopy_ylim(projection_reference))

    lon_min = np.nanmin(lon2d)
    lon_max = np.nanmax(lon2d)
    lat_min = np.nanmin(lat2d)
    lat_max = np.nanmax(lat2d)
    lon_step = 5 if lon_max - lon_min > 10 else 2
    lat_step = 5 if lat_max - lat_min > 10 else 2
    gl = add_outside_map_ticks(ax, fontsize=14, xpadding=8, ypadding=8)
    gl.xlocator = mticker.FixedLocator(
        np.arange(np.floor(lon_min / lon_step) * lon_step, lon_max + lon_step, lon_step)
    )
    gl.ylocator = mticker.FixedLocator(
        np.arange(np.floor(lat_min / lat_step) * lat_step, lat_max + lat_step, lat_step)
    )

    ax.plot(
        track_df["wrf_lon"],
        track_df["wrf_lat"],
        color="tab:red",
        marker="o",
        linewidth=1.6,
        markersize=4.5,
        transform=ccrs.PlateCarree(),
        label="WRF SLP minimum",
    )
    ax.plot(
        track_df["era5_lon"],
        track_df["era5_lat"],
        color="black",
        marker="s",
        linewidth=1.6,
        markersize=4.0,
        transform=ccrs.PlateCarree(),
        label="ERA5 SLP minimum",
    )

    first = track_df.iloc[0]
    last = track_df.iloc[-1]
    ax.text(
        first["era5_lon"],
        first["era5_lat"],
        "Start",
        transform=ccrs.PlateCarree(),
        fontsize=11,
        ha="left",
        va="bottom",
        color="0.25",
    )
    ax.text(
        last["era5_lon"],
        last["era5_lat"],
        "End",
        transform=ccrs.PlateCarree(),
        fontsize=11,
        ha="left",
        va="bottom",
        color="0.25",
    )

    mean_distance = float(track_df["center_distance_km"].mean())
    ax.set_title(
        f"{domain_name.upper()} typhoon center track from SLP minima\nMean center distance = {mean_distance:.1f} km",
        fontsize=15,
        pad=12,
    )
    ax.legend(frameon=False, fontsize=12, loc="upper right")
    save_figure(fig, out_path, dpi=300)


def plot_key_hour_slp_map(
    out_path: Path,
    lon2d,
    lat2d,
    projection_reference,
    wrf_slp: xr.DataArray,
    era_slp: xr.DataArray,
    time_value,
    wrf_center: pd.Series,
    era_center: pd.Series,
) -> None:
    wrf_proj = get_cartopy(projection_reference)
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16.5, 5.8),
        subplot_kw={"projection": wrf_proj},
    )

    wrf_values = np.asarray(wrf_slp.sel(time=time_value).values, dtype=float)
    era_values = np.asarray(era_slp.sel(time=time_value).values, dtype=float)
    diff_values = wrf_values - era_values
    time_text = pd.Timestamp(time_value).strftime("%Y-%m-%d %H:%M UTC")

    slp_min = float(np.nanmin([np.nanmin(wrf_values), np.nanmin(era_values)]))
    slp_max = float(np.nanmax([np.nanmax(wrf_values), np.nanmax(era_values)]))
    diff_abs = float(np.nanmax(np.abs(diff_values)))
    if not np.isfinite(diff_abs) or diff_abs <= 0:
        diff_abs = 1.0

    panel_specs = [
        (wrf_values, "viridis", slp_min, slp_max, f"WRF SLP at {time_text}", "hPa"),
        (era_values, "viridis", slp_min, slp_max, f"ERA5 SLP at {time_text}", "hPa"),
        (diff_values, "RdBu_r", -diff_abs, diff_abs, f"WRF minus ERA5 SLP at {time_text}", "hPa"),
    ]

    for ax, (field, cmap, vmin, vmax, title, label) in zip(axes, panel_specs):
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5)
        ax.set_xlim(cartopy_xlim(projection_reference))
        ax.set_ylim(cartopy_ylim(projection_reference))
        mesh = ax.pcolormesh(
            lon2d,
            lat2d,
            field,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(title, fontsize=12, pad=8)
        add_outside_map_ticks(ax, fontsize=11, xpadding=6, ypadding=6)
        fig.colorbar(mesh, ax=ax, orientation="vertical", shrink=0.82, pad=0.04, label=label)

    for ax in axes[:2]:
        ax.scatter(
            wrf_center["wrf_lon"],
            wrf_center["wrf_lat"],
            color="tab:red",
            marker="o",
            s=48,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )
        ax.scatter(
            era_center["era5_lon"],
            era_center["era5_lat"],
            color="white",
            edgecolor="black",
            marker="s",
            s=42,
            transform=ccrs.PlateCarree(),
            zorder=5,
        )

    fig.suptitle("Key-hour typhoon structure check using sea level pressure", fontsize=14, y=0.98)
    fig.subplots_adjust(left=0.03, right=0.985, bottom=0.08, top=0.90, wspace=0.20)
    save_figure(fig, out_path, dpi=300, tight=False)


class EmeryGridValidator:
    def __init__(
        self,
        *,
        domain_name: str,
        wrf_path: Path,
        era_path: Path,
        out_root: Path,
        key_hour_count: int,
        key_hour_min_gap_hours: float,
    ) -> None:
        self.domain_name = domain_name
        self.wrf_path = Path(wrf_path)
        self.era_path = Path(era_path)
        self.out_dir = ensure_dir(out_root / f"grid_{domain_name}_era5")
        self.key_hour_count = key_hour_count
        self.key_hour_min_gap_hours = key_hour_min_gap_hours

    def _load_wrf(self) -> tuple[xr.Dataset, np.ndarray, np.ndarray, object]:
        nc = Dataset(str(self.wrf_path))
        wrf_time = to_datetime64_from_wrf_times(getvar(nc, "Times", timeidx=ALL_TIMES))
        projection_reference = getvar(nc, "T2", timeidx=0)

        t2 = getvar(nc, "T2", timeidx=ALL_TIMES)
        u10 = getvar(nc, "U10", timeidx=ALL_TIMES)
        v10 = getvar(nc, "V10", timeidx=ALL_TIMES)
        rain = getvar(nc, "RAINC", timeidx=ALL_TIMES) + getvar(nc, "RAINNC", timeidx=ALL_TIMES)
        slp = getvar(nc, "slp", timeidx=ALL_TIMES)
        xlat = getvar(nc, "XLAT", timeidx=0)
        xlon = getvar(nc, "XLONG", timeidx=0)

        wrf = xr.Dataset(
            {
                "T2": (("time", "south_north", "west_east"), np.asarray(t2)),
                "U10": (("time", "south_north", "west_east"), np.asarray(u10)),
                "V10": (("time", "south_north", "west_east"), np.asarray(v10)),
                "RAIN": (("time", "south_north", "west_east"), np.asarray(rain)),
                "SLP": (("time", "south_north", "west_east"), np.asarray(slp)),
            },
            coords={
                "time": wrf_time,
                "XLAT": (("south_north", "west_east"), np.asarray(xlat)),
                "XLONG": (("south_north", "west_east"), np.asarray(xlon)),
            },
        )
        wrf["T2C"] = wrf["T2"] - 273.15
        wrf["WS10"] = np.sqrt(wrf["U10"] ** 2 + wrf["V10"] ** 2)
        wrf["P_RATE"], wrf_mode = derive_precip_rate(wrf["RAIN"])
        return wrf, np.asarray(xlat), np.asarray(xlon), projection_reference, wrf_mode

    def _load_era(self) -> tuple[xr.Dataset, str]:
        era = xr.open_dataset(self.era_path)
        era["T2C"] = era["t2m"] - 273.15
        era["WS10"] = np.sqrt(era["u10"] ** 2 + era["v10"] ** 2)
        era["SLP"] = era["msl"] / 100.0
        era["TPMM"] = era["tp"] * 1000.0
        era["P_RATE"], era_mode = derive_precip_rate(era["TPMM"])
        return era, era_mode

    def run(self) -> None:
        print(f"\n--- Emery-style grid validation for {self.domain_name.upper()} ---")
        if not self.wrf_path.exists():
            raise FileNotFoundError(f"WRF file not found: {self.wrf_path}")
        if not self.era_path.exists():
            raise FileNotFoundError(f"ERA5 file not found: {self.era_path}")

        wrf, lat2d, lon2d, projection_reference, wrf_precip_mode = self._load_wrf()
        era, era_precip_mode = self._load_era()

        (self.out_dir / "precip_processing.txt").write_text(
            f"WRF precipitation mode: {wrf_precip_mode}\nERA5 precipitation mode: {era_precip_mode}\n",
            encoding="utf-8",
        )

        wrf, era = align_by_common_time(wrf, era)
        time_slice = slice(VALID_START, VALID_END)
        wrf = wrf.sel(time=time_slice)
        era = era.sel(time=time_slice)

        wrf_pr = wrf[["P_RATE"]].dropna("time", how="all")
        era_pr = era[["P_RATE"]].dropna("time", how="all")
        wrf_pr, era_pr = align_by_common_time(wrf_pr, era_pr)

        metrics_rows = []
        var_specs = [
            ("T2C", wrf["T2C"], era["T2C"], "°C", None, None),
            ("WS10", wrf["WS10"], era["WS10"], "m/s", None, None),
            ("SLP", wrf["SLP"], era["SLP"], "hPa", None, None),
            ("P_RATE", wrf_pr["P_RATE"], era_pr["P_RATE"], "mm/h", -5, 5),
        ]

        for variable_name, wrf_da, era_da, unit, bias_limit_low, bias_limit_high in var_specs:
            wrf_mean = wrf_da.mean(("south_north", "west_east"), skipna=True).values
            era_mean = era_da.mean(("south_north", "west_east"), skipna=True).values
            metrics = calc_emery_metrics(wrf_mean, era_mean)
            metrics["variable"] = variable_name
            metrics_rows.append(metrics)

            save_ts_plot(
                self.out_dir / f"TS_{variable_name}.png",
                pd.to_datetime(wrf_da["time"].values),
                wrf_mean,
                era_mean,
                model_label="WRF-Chem",
                reference_label="ERA5",
                ylabel=unit,
                title=grid_timeseries_title(variable_name),
                ylim=grid_timeseries_ylim(variable_name),
            )

            bias_map = (wrf_da - era_da).mean("time")
            rmse_map = np.sqrt(((wrf_da - era_da) ** 2).mean("time"))
            plot_map_wrf_projection(
                self.out_dir / f"MAP_Bias_{variable_name}.png",
                lon2d,
                lat2d,
                bias_map.values,
                projection_reference,
                title=grid_map_title("Bias", "Pr" if variable_name == "P_RATE" else variable_name.replace("C", "")),
                colorbar_label=unit,
                cmap="RdBu_r",
                vmin=bias_limit_low,
                vmax=bias_limit_high,
            )
            plot_map_wrf_projection(
                self.out_dir / f"MAP_RMSE_{variable_name}.png",
                lon2d,
                lat2d,
                rmse_map.values,
                projection_reference,
                title=grid_map_title("RMSE", "Pr" if variable_name == "P_RATE" else variable_name.replace("C", "")),
                colorbar_label=unit,
                cmap="viridis",
                vmin=0 if variable_name == "P_RATE" else None,
                vmax=10 if variable_name == "P_RATE" else None,
            )

        metrics_to_dataframe(metrics_rows).round(4).to_csv(
            self.out_dir / "metrics_grid_summary.csv",
            index=False,
        )

        wrf_centers = extract_slp_centers(wrf["SLP"], lat2d, lon2d, label="wrf")
        era_centers = extract_slp_centers(era["SLP"], lat2d, lon2d, label="era5")
        track_df = wrf_centers.merge(era_centers, on="time", how="inner")
        track_df["center_distance_km"] = track_df.apply(
            lambda row: haversine_km(row["wrf_lon"], row["wrf_lat"], row["era5_lon"], row["era5_lat"]),
            axis=1,
        )
        track_df.to_csv(self.out_dir / "slp_center_track.csv", index=False, float_format="%.4f")

        pd.DataFrame(
            [
                {
                    "domain": self.domain_name,
                    "mean_center_distance_km": float(track_df["center_distance_km"].mean()),
                    "median_center_distance_km": float(track_df["center_distance_km"].median()),
                    "max_center_distance_km": float(track_df["center_distance_km"].max()),
                }
            ]
        ).to_csv(self.out_dir / "slp_center_track_summary.csv", index=False, float_format="%.4f")

        plot_slp_center_track(
            self.out_dir / "SLP_center_track.png",
            lon2d,
            lat2d,
            projection_reference,
            track_df,
            domain_name=self.domain_name,
        )

        key_times = select_key_times(
            track_df,
            count=self.key_hour_count,
            min_gap_hours=self.key_hour_min_gap_hours,
        )
        key_hour_dir = ensure_dir(self.out_dir / "key_hour_slp_maps")
        for key_time in key_times:
            wrf_center = track_df.loc[track_df["time"] == key_time].iloc[0]
            era_center = track_df.loc[track_df["time"] == key_time].iloc[0]
            time_tag = key_time.strftime("%Y%m%d_%HUTC")
            plot_key_hour_slp_map(
                key_hour_dir / f"SLP_key_hour_{time_tag}.png",
                lon2d,
                lat2d,
                projection_reference,
                wrf["SLP"],
                era["SLP"],
                np.datetime64(key_time),
                wrf_center,
                era_center,
            )

        print(f"Grid results saved to: {self.out_dir}")


def station_id_from_filename(name: str) -> str | None:
    match = re.match(r"^([0-9A-Za-z]+)_", name)
    return match.group(1) if match else None


def read_obs_timeseries(path: Path, target_var: str) -> pd.DataFrame:
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    time_col = next((column for column in df.columns if column.lower() in {"datetime", "time"}), None)
    if time_col is None:
        return pd.DataFrame()

    df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
    df = df.dropna(subset=[time_col]).set_index(time_col).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.rename(columns={column: OBS_RENAME[column] for column in df.columns if column in OBS_RENAME})

    if target_var not in df.columns:
        return pd.DataFrame()

    df[target_var] = pd.to_numeric(df[target_var], errors="coerce")
    return df[[target_var]]


def read_wrf_station(path: Path, target_var: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "time" not in df.columns:
        return pd.DataFrame()

    df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S", errors="coerce")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="first")]
    lower_map = {column: column.lower() for column in df.columns}
    df = df.rename(columns=lower_map)

    if target_var not in df.columns:
        return pd.DataFrame()

    df[target_var] = pd.to_numeric(df[target_var], errors="coerce")
    return df[[target_var]]


class EmeryStationValidator:
    def __init__(
        self,
        *,
        out_root: Path,
        hourly_o3_cutoff_ugm3: float,
        obs_dir: Path,
        wrf_dir: Path,
    ) -> None:
        self.target_var = "o3"
        self.unit_label = "($\\mu g/m^3$)"
        self.hourly_o3_cutoff_ugm3 = hourly_o3_cutoff_ugm3
        self.obs_dir = Path(obs_dir)
        self.wrf_dir = Path(wrf_dir)
        self.root = ensure_dir(out_root / "station_o3")
        self.dirs = {
            "hourly": ensure_dir(self.root / "Hourly_Plots"),
            "rolling": ensure_dir(self.root / "Rolling8h_Plots"),
            "mda8": ensure_dir(self.root / "MDA8_Plots"),
            "stats": ensure_dir(self.root / "Overall_Stats"),
        }

    def _plot_single_station(
        self,
        station_id: str,
        obs: pd.DataFrame,
        wrf: pd.DataFrame,
        out_dir: Path,
        tag: str,
    ) -> None:
        common_idx = obs.index.intersection(wrf.index)
        if common_idx.empty:
            return

        fig, ax = plt.subplots(figsize=(10, 4.2))
        ylim = station_timeseries_ylim(tag)
        plot_validation_timeseries(
            ax,
            wrf.index,
            wrf[self.target_var],
            obs[self.target_var],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit_label}",
            title=station_series_title(station_id, tag),
            xlabel="Time (UTC)",
            model_times=wrf.index,
            reference_times=obs.index,
            ylim=ylim,
        )
        finalize_validation_layout(fig, kind="timeseries")
        save_figure(fig, out_dir / f"{station_id}_{tag}.png", dpi=300, tight=False)

        model_lower, model_upper, _ = build_rmse_band(
            wrf.loc[common_idx, self.target_var].values,
            obs.loc[common_idx, self.target_var].values,
            lower_bound=0.0,
        )
        band_df = pd.DataFrame({"lower": model_lower, "upper": model_upper}, index=common_idx).reindex(wrf.index)
        fig_ci, ax_ci = plt.subplots(figsize=(10, 4.2))
        plot_validation_timeseries(
            ax_ci,
            wrf.index,
            wrf[self.target_var],
            obs[self.target_var],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit_label}",
            title=station_series_title(station_id, tag),
            xlabel="Time (UTC)",
            model_times=wrf.index,
            reference_times=obs.index,
            model_lower=band_df["lower"].values,
            model_upper=band_df["upper"].values,
            ylim=ylim,
        )
        finalize_validation_layout(fig_ci, kind="timeseries")
        save_figure(fig_ci, out_dir / f"{station_id}_{tag}_CI.png", dpi=300, tight=False)

    def _summarize_group(
        self,
        data_map: dict[str, dict[str, pd.DataFrame]],
        *,
        tag: str,
        benchmark_profile: str | None,
        nmb_nme_cutoff: float | None,
    ) -> None:
        all_obs = []
        all_wrf = []
        obs_frames = []
        wrf_frames = []
        station_rows = []

        for station_id, data in data_map.items():
            merged = pd.merge(
                data["obs"],
                data["wrf"],
                left_index=True,
                right_index=True,
                how="inner",
                suffixes=("_obs", "_wrf"),
            ).dropna()
            if merged.empty:
                continue

            obs_values = merged[f"{self.target_var}_obs"].values
            wrf_values = merged[f"{self.target_var}_wrf"].values
            all_obs.append(obs_values)
            all_wrf.append(wrf_values)
            obs_frames.append(merged[[f"{self.target_var}_obs"]])
            wrf_frames.append(merged[[f"{self.target_var}_wrf"]])

            row = calc_emery_metrics(
                wrf_values,
                obs_values,
                nmb_nme_cutoff=nmb_nme_cutoff,
                benchmark_profile=benchmark_profile,
            )
            row["variable"] = f"{station_id}_{tag}"
            station_rows.append(row)

        if not all_obs:
            return

        flat_obs = np.concatenate(all_obs)
        flat_wrf = np.concatenate(all_wrf)
        total_metrics = calc_emery_metrics(
            flat_wrf,
            flat_obs,
            nmb_nme_cutoff=nmb_nme_cutoff,
            benchmark_profile=benchmark_profile,
        )
        total_metrics["variable"] = f"{self.target_var}_{tag}"
        metrics_to_dataframe([total_metrics]).round(4).to_csv(
            self.dirs["stats"] / f"metrics_comprehensive_{tag}.csv",
            index=False,
        )
        metrics_to_dataframe(station_rows).round(4).to_csv(
            self.dirs["stats"] / f"metrics_by_station_{tag}.csv",
            index=False,
        )

        fig_scatter, ax_scatter = plt.subplots(figsize=(6.5, 6.5))
        finalize_validation_layout(fig_scatter, kind="scatter")
        plot_validation_scatter(
            ax_scatter,
            flat_obs,
            flat_wrf,
            xlabel=f"Observed O3 {self.unit_label}",
            ylabel=f"Simulated O3 {self.unit_label}",
            title=scatter_title(tag),
            point_color=scatter_color(tag),
            stats_text=format_stats_text(total_metrics),
        )
        save_figure(fig_scatter, self.dirs["stats"] / f"Scatter_{tag}.png", dpi=300, tight=False)

        df_obs_mean = pd.concat(obs_frames).groupby(level=0).mean()
        df_wrf_mean = pd.concat(wrf_frames).groupby(level=0).mean()
        ylim = station_timeseries_ylim(tag)

        fig_ts, ax_ts = plt.subplots(figsize=(9, 4.5))
        plot_validation_timeseries(
            ax_ts,
            df_wrf_mean.index,
            df_wrf_mean[f"{self.target_var}_wrf"],
            df_obs_mean[f"{self.target_var}_obs"],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit_label}",
            title=regional_series_title(tag),
            xlabel="Time (UTC)",
            model_times=df_wrf_mean.index,
            reference_times=df_obs_mean.index,
            ylim=ylim,
        )
        finalize_validation_layout(fig_ts, kind="timeseries")
        save_figure(fig_ts, self.dirs["stats"] / f"Regional_Mean_TS_{tag}.png", dpi=300, tight=False)

        common_idx = df_wrf_mean.index.intersection(df_obs_mean.index)
        if not common_idx.empty:
            model_lower, model_upper, _ = build_rmse_band(
                df_wrf_mean.loc[common_idx, f"{self.target_var}_wrf"].values,
                df_obs_mean.loc[common_idx, f"{self.target_var}_obs"].values,
                lower_bound=0.0,
            )
            band_df = pd.DataFrame({"lower": model_lower, "upper": model_upper}, index=common_idx).reindex(df_wrf_mean.index)
            fig_ci, ax_ci = plt.subplots(figsize=(9, 4.5))
            plot_validation_timeseries(
                ax_ci,
                df_wrf_mean.index,
                df_wrf_mean[f"{self.target_var}_wrf"],
                df_obs_mean[f"{self.target_var}_obs"],
                model_label="WRF-Chem",
                reference_label="OBS",
                ylabel=f"{self.target_var.upper()} {self.unit_label}",
                title=regional_series_title(tag),
                xlabel="Time (UTC)",
                model_times=df_wrf_mean.index,
                reference_times=df_obs_mean.index,
                model_lower=band_df["lower"].values,
                model_upper=band_df["upper"].values,
                ylim=ylim,
            )
            finalize_validation_layout(fig_ci, kind="timeseries")
            save_figure(fig_ci, self.dirs["stats"] / f"Regional_Mean_TS_{tag}_CI.png", dpi=300, tight=False)

    def run(self) -> None:
        print("\n--- Emery-style station O3 validation ---")
        if not self.obs_dir.exists():
            raise FileNotFoundError(f"Observation directory not found: {self.obs_dir}")
        if not self.wrf_dir.exists():
            raise FileNotFoundError(f"WRF station directory not found: {self.wrf_dir}")

        wrf_files = sorted(list(self.wrf_dir.glob("*.csv")) + list(self.wrf_dir.glob("*.xlsx")))
        obs_files = list(self.obs_dir.glob("*_timeseries.csv")) + list(self.obs_dir.glob("*_timeseries.xlsx"))
        obs_map = {station_id_from_filename(path.name): path for path in obs_files if station_id_from_filename(path.name)}

        data_hourly: dict[str, dict[str, pd.DataFrame]] = {}
        data_running: dict[str, dict[str, pd.DataFrame]] = {}
        data_mda8: dict[str, dict[str, pd.DataFrame]] = {}

        for wrf_file in wrf_files:
            station_id = station_id_from_filename(wrf_file.name)
            if station_id is None or station_id not in obs_map:
                continue

            df_wrf = read_wrf_station(wrf_file, self.target_var)
            df_obs = read_obs_timeseries(obs_map[station_id], self.target_var)
            if df_wrf.empty or df_obs.empty:
                continue

            df_obs = df_obs.loc[df_wrf.index.min():df_wrf.index.max()]
            if df_obs.empty:
                continue

            data_hourly[station_id] = {"obs": df_obs, "wrf": df_wrf}
            self._plot_single_station(station_id, df_obs, df_wrf, self.dirs["hourly"], "Hourly")

            df_wrf_running = calc_centered_running_8h(df_wrf)
            df_obs_running = calc_centered_running_8h(df_obs)
            if not df_wrf_running.empty and not df_obs_running.empty:
                data_running[station_id] = {"obs": df_obs_running, "wrf": df_wrf_running}
                self._plot_single_station(station_id, df_obs_running, df_wrf_running, self.dirs["rolling"], "Rolling8h")

            df_wrf_mda8 = calc_mda8_series(df_wrf)
            df_obs_mda8 = calc_mda8_series(df_obs)
            if not df_wrf_mda8.empty and not df_obs_mda8.empty:
                data_mda8[station_id] = {"obs": df_obs_mda8, "wrf": df_wrf_mda8}
                self._plot_single_station(station_id, df_obs_mda8, df_wrf_mda8, self.dirs["mda8"], "MDA8")

        self._summarize_group(
            data_hourly,
            tag="Hourly",
            benchmark_profile="o3_hourly",
            nmb_nme_cutoff=self.hourly_o3_cutoff_ugm3,
        )
        self._summarize_group(
            data_running,
            tag="Rolling8h",
            benchmark_profile=None,
            nmb_nme_cutoff=None,
        )
        self._summarize_group(
            data_mda8,
            tag="MDA8",
            benchmark_profile="o3_mda8",
            nmb_nme_cutoff=None,
        )

        print(f"Station results saved to: {self.root}")


def main() -> None:
    args = parse_args()
    run_paths = build_run_paths(args)
    output_tag = sanitize_tag(infer_output_tag(args))
    output_name = "emery2017_recommended_validation"
    if output_tag is not None:
        output_name = f"{output_name}_{output_tag}"
    out_root = ensure_dir(PATHS["results_validation_root"] / output_name)
    write_method_summary(out_root, args.hourly_o3_cutoff_ugm3)
    write_input_summary(out_root, run_paths)

    if not args.skip_grid:
        domains = ["d01", "d02"] if args.domain == "both" else [args.domain]
        for domain_name in domains:
            grid_validator = EmeryGridValidator(
                domain_name=domain_name,
                wrf_path=run_paths[f"wrf_{domain_name}"],
                era_path=run_paths[f"era5_{domain_name}"],
                out_root=out_root,
                key_hour_count=args.key_hour_count,
                key_hour_min_gap_hours=args.key_hour_min_gap_hours,
            )
            grid_validator.run()

    if not args.skip_station:
        station_validator = EmeryStationValidator(
            out_root=out_root,
            hourly_o3_cutoff_ugm3=args.hourly_o3_cutoff_ugm3,
            obs_dir=run_paths["obs_dir"],
            wrf_dir=run_paths["station_wrf_dir"],
        )
        station_validator.run()

    print(f"\n[Emery-style validation completed] Output root: {out_root}")


if __name__ == "__main__":
    main()
