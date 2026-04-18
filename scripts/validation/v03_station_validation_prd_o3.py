from __future__ import annotations

import re
import math
import sys
import numpy as np
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import apply_manuscript_style, save_figure
from scripts.validation.hourly_o3_emery_utils import (
    EMERY_HOURLY_O3_COLUMNS,
    calc_hourly_o3_emery_metrics,
    format_hourly_o3_stats_text,
    is_emery_hourly_o3_context,
)
from validation_plot_utils import (
    build_rmse_band,
    calc_mda8_series,
    finalize_validation_layout,
    plot_validation_scatter,
    plot_validation_timeseries,
    regional_series_title,
    scatter_color,
    scatter_title,
    station_timeseries_ylim,
    station_series_title,
)


OBS_DIR = PATHS["obs_prd_utc_dir"]
WRF_DIR = PATHS["wrf_station_prd_dir"]
OUT_ROOT = ensure_dir(PATHS["results_validation_root"] / "plots_obs_vs_wrf_PRD_per_station")
apply_manuscript_style()

DIR_HOURLY_PLOTS = OUT_ROOT / "Hourly_Plots_Per_Station"
DIR_ROLLING_PLOTS = OUT_ROOT / "Rolling8h_Plots_Per_Station"
DIR_MDA8_PLOTS = OUT_ROOT / "MDA8_Plots_Per_Station"
DIR_STATS = OUT_ROOT / "Overall_Stats"

for d in [DIR_HOURLY_PLOTS, DIR_ROLLING_PLOTS, DIR_MDA8_PLOTS, DIR_STATS]:
    d.mkdir(parents=True, exist_ok=True)

TARGET_VAR = "o3"
UNIT_LABEL = "($\\mu g/m^3$)"

OBS_RENAME = {
    "O3": "o3", "NO2": "no2", "SO2": "so2",
    "CO": "co", "PM10": "PM10", "PM2.5": "PM2_5_DRY",
}


# 统计指标计算
def calc_stats(mod, obs):
    """
    计算环境科学常用的验证指标: Bias, RMSE, NMB, NME, IOA, R, R2
    """
    m = np.asarray(mod).flatten()
    o = np.asarray(obs).flatten()

    mask = np.isfinite(m) & np.isfinite(o)
    m = m[mask]
    o = o[mask]

    empty_stats = {k: np.nan for k in ["Bias", "RMSE", "NMB", "NME", "IOA", "R", "R2"]}

    if len(m) < 2:
        return empty_stats

    mean_o = np.mean(o)
    diff = m - o
    bias = np.mean(diff)
    rmse = np.sqrt(np.mean(diff ** 2))

    if abs(mean_o) > 1e-10:
        nmb = (np.sum(diff) / np.sum(o)) * 100
        nme = (np.sum(np.abs(diff)) / np.sum(o)) * 100
    else:
        nmb = np.nan
        nme = np.nan

    r_val, _ = stats.pearsonr(m, o)
    r2 = r_val ** 2

    numerator = np.sum(diff ** 2)
    denominator = np.sum((np.abs(m - mean_o) + np.abs(o - mean_o)) ** 2)
    if denominator > 1e-10:
        ioa = 1 - (numerator / denominator)
    else:
        ioa = np.nan

    return {
        "Bias": bias,
        "RMSE": rmse,
        "NMB": nmb,
        "NME": nme,
        "IOA": ioa,
        "R": r_val,
        "R2": r2
    }


def calc_summary_stats(mod, obs, plot_type: str):
    if is_emery_hourly_o3_context(plot_type, TARGET_VAR):
        return calc_hourly_o3_emery_metrics(mod, obs)
    return calc_stats(mod, obs)


def build_scatter_stats_text(stats_dict, plot_type: str) -> str | None:
    if is_emery_hourly_o3_context(plot_type, TARGET_VAR):
        return format_hourly_o3_stats_text(stats_dict)
    if np.isfinite(stats_dict.get("R", np.nan)):
        return f"R = {stats_dict['R']:.2f}"
    return None


# 数据读取处理
def station_id_from_filename(name: str) -> str | None:
    m = re.match(r"^([0-9A-Za-z]+)_", name)
    return m.group(1) if m else None


def read_obs_timeseries(fp: Path) -> pd.DataFrame:
    if fp.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(fp)
    else:
        df = pd.read_csv(fp)

    dt_col = next((c for c in df.columns if c.lower() in ["datetime", "time"]), None)
    if not dt_col: return pd.DataFrame()

    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    df = df.dropna(subset=[dt_col]).set_index(dt_col).sort_index()
    df = df[~df.index.duplicated(keep='first')]
    df = df.rename(columns={c: OBS_RENAME[c] for c in df.columns if c in OBS_RENAME})

    if TARGET_VAR in df.columns:
        df[TARGET_VAR] = pd.to_numeric(df[TARGET_VAR], errors="coerce")
        return df[[TARGET_VAR]]
    return pd.DataFrame()


def read_wrf_station(fp: Path) -> pd.DataFrame:
    df = pd.read_csv(fp)
    if "time" not in df.columns: return pd.DataFrame()

    df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S", errors="coerce")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep='first')]

    rename_map = {c: c.lower() for c in df.columns if c.lower() == TARGET_VAR}
    df = df.rename(columns=rename_map)

    if TARGET_VAR in df.columns:
        df[TARGET_VAR] = pd.to_numeric(df[TARGET_VAR], errors="coerce")
        return df[[TARGET_VAR]]
    return pd.DataFrame()


def calc_rolling_8h(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty: return df
    df_roll = df.rolling('8h', min_periods=6).mean()
    return df_roll.dropna()


# 画图

def plot_single_station(sid: str, obs: pd.DataFrame, wrf: pd.DataFrame, out_dir: Path, plot_type: str):
    t_start, t_end = wrf.index.min(), wrf.index.max()
    obs_clipped = obs.loc[t_start:t_end] if not obs.empty else obs
    wrf_clipped = wrf

    fig, ax = plt.subplots(figsize=(12, 5))
    ylim = station_timeseries_ylim(plot_type)
    if obs_clipped.empty:
        ax.text(0.5, 0.5, "OBS Data Missing", transform=ax.transAxes, ha='center', color='red')
    else:
        common_idx = wrf_clipped.index.intersection(obs_clipped.index)
        plot_validation_timeseries(
            ax,
            wrf_clipped.index,
            wrf_clipped[TARGET_VAR],
            obs_clipped[TARGET_VAR],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{TARGET_VAR.upper()} {UNIT_LABEL}",
            title=station_series_title(sid, plot_type),
            xlabel="Time (UTC)",
            model_times=wrf_clipped.index,
            reference_times=obs_clipped.index,
            ylim=ylim,
        )
    finalize_validation_layout(fig, kind="timeseries")
    save_figure(fig, out_dir / f"{sid}_{plot_type}.png", dpi=300, tight=False)

    if obs_clipped.empty or common_idx.empty:
        return

    model_lower, model_upper, _ = build_rmse_band(
        wrf_clipped.loc[common_idx, TARGET_VAR].values,
        obs_clipped.loc[common_idx, TARGET_VAR].values,
        lower_bound=0.0,
    )
    band_df = pd.DataFrame({"lower": model_lower, "upper": model_upper}, index=common_idx).reindex(wrf_clipped.index)
    fig_ci, ax_ci = plt.subplots(figsize=(12, 5))
    plot_validation_timeseries(
        ax_ci,
        wrf_clipped.index,
        wrf_clipped[TARGET_VAR],
        obs_clipped[TARGET_VAR],
        model_label="WRF-Chem",
        reference_label="OBS",
        ylabel=f"{TARGET_VAR.upper()} {UNIT_LABEL}",
        title=station_series_title(sid, plot_type),
        xlabel="Time (UTC)",
        model_times=wrf_clipped.index,
        reference_times=obs_clipped.index,
        model_lower=band_df["lower"].values,
        model_upper=band_df["upper"].values,
        ylim=ylim,
    )
    finalize_validation_layout(fig_ci, kind="timeseries")
    save_figure(fig_ci, out_dir / f"{sid}_{plot_type}_CI.png", dpi=300, tight=False)


def plot_statistics_summary(data_map: dict, out_dir: Path, plot_type: str):
    all_obs, all_wrf = [], []
    list_obs_dfs, list_wrf_dfs = [], []

    for sid, d in data_map.items():
        merged = pd.merge(d['obs'], d['wrf'], left_index=True, right_index=True, how='inner',
                          suffixes=('_obs', '_wrf')).dropna()
        if not merged.empty:
            all_obs.extend(merged[f'{TARGET_VAR}_obs'].values)
            all_wrf.extend(merged[f'{TARGET_VAR}_wrf'].values)
            list_obs_dfs.append(merged[[f'{TARGET_VAR}_obs']])
            list_wrf_dfs.append(merged[[f'{TARGET_VAR}_wrf']])

    if not all_obs: return

    obs_arr, wrf_arr = np.array(all_obs), np.array(all_wrf)

    # 计算综合统计指标
    stats_dict = calc_summary_stats(wrf_arr, obs_arr, plot_type)

    row = {"variable": f"{TARGET_VAR}_{plot_type}"}
    row.update(stats_dict)

    stats_df = pd.DataFrame([row])
    if is_emery_hourly_o3_context(plot_type, TARGET_VAR):
        cols_order = EMERY_HOURLY_O3_COLUMNS
    else:
        cols_order = ["variable", "R", "R2", "IOA", "Bias", "RMSE", "NMB", "NME"]
    for c in cols_order:
        if c not in stats_df.columns:
            stats_df[c] = np.nan

    stats_df = stats_df[cols_order]
    stats_df.to_csv(out_dir / f"metrics_comprehensive_{plot_type}.csv", index=False, float_format="%.4f")

    # 散点图
    fig1, ax1 = plt.subplots(figsize=(6.5, 6.5))
    finalize_validation_layout(fig1, kind="scatter")
    plot_validation_scatter(
        ax1,
        obs_arr,
        wrf_arr,
        xlabel=f"Observed O3 {UNIT_LABEL}",
        ylabel=f"Simulated O3 {UNIT_LABEL}",
        title=scatter_title(plot_type),
        point_color=scatter_color(plot_type),
        stats_text=build_scatter_stats_text(stats_dict, plot_type),
    )
    save_figure(fig1, out_dir / f"ScatterPlot_{plot_type}.png", dpi=300, tight=False)

    # 区域平均时序图
    df_obs_mean = pd.concat(list_obs_dfs).groupby(level=0).mean()
    df_wrf_mean = pd.concat(list_wrf_dfs).groupby(level=0).mean()
    ylim = station_timeseries_ylim(plot_type)

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    plot_validation_timeseries(
        ax2,
        df_wrf_mean.index,
        df_wrf_mean[f'{TARGET_VAR}_wrf'],
        df_obs_mean[f'{TARGET_VAR}_obs'],
        model_label="WRF-Chem",
        reference_label="OBS",
        ylabel=f"{TARGET_VAR.upper()} {UNIT_LABEL}",
        title=regional_series_title(plot_type),
        xlabel="Time (UTC)",
        model_times=df_wrf_mean.index,
        reference_times=df_obs_mean.index,
        ylim=ylim,
    )
    finalize_validation_layout(fig2, kind="timeseries")
    save_figure(fig2, out_dir / f"RegionalAvg_TS_{plot_type}.png", dpi=300, tight=False)

    model_lower, model_upper, _ = build_rmse_band(
        df_wrf_mean.loc[df_wrf_mean.index.intersection(df_obs_mean.index), f'{TARGET_VAR}_wrf'].values,
        df_obs_mean.loc[df_wrf_mean.index.intersection(df_obs_mean.index), f'{TARGET_VAR}_obs'].values,
        lower_bound=0.0,
    )
    common_idx = df_wrf_mean.index.intersection(df_obs_mean.index)
    band_df = pd.DataFrame({"lower": model_lower, "upper": model_upper}, index=common_idx).reindex(df_wrf_mean.index)
    fig2_ci, ax2_ci = plt.subplots(figsize=(9, 4.5))
    plot_validation_timeseries(
        ax2_ci,
        df_wrf_mean.index,
        df_wrf_mean[f'{TARGET_VAR}_wrf'],
        df_obs_mean[f'{TARGET_VAR}_obs'],
        model_label="WRF-Chem",
        reference_label="OBS",
        ylabel=f"{TARGET_VAR.upper()} {UNIT_LABEL}",
        title=regional_series_title(plot_type),
        xlabel="Time (UTC)",
        model_times=df_wrf_mean.index,
        reference_times=df_obs_mean.index,
        model_lower=band_df["lower"].values,
        model_upper=band_df["upper"].values,
        ylim=ylim,
    )
    finalize_validation_layout(fig2_ci, kind="timeseries")
    save_figure(fig2_ci, out_dir / f"RegionalAvg_TS_{plot_type}_CI.png", dpi=300, tight=False)


# 主程序
def main():
    wrf_files = sorted(list(WRF_DIR.glob("*.csv")) + list(WRF_DIR.glob("*.xlsx")))
    if not wrf_files: raise FileNotFoundError(f"No WRF files in {WRF_DIR}")
    obs_files_all = list(OBS_DIR.glob("*_timeseries.csv")) + list(OBS_DIR.glob("*_timeseries.xlsx"))
    obs_map = {station_id_from_filename(fp.name): fp for fp in obs_files_all if station_id_from_filename(fp.name)}

    data_raw, data_rolling, data_mda8 = {}, {}, {}

    for wrf_fp in wrf_files:
        sid = station_id_from_filename(wrf_fp.name)
        if not sid: continue
        df_wrf = read_wrf_station(wrf_fp)
        if df_wrf.empty: continue

        df_obs = pd.DataFrame()
        if sid in obs_map:
            df_obs = read_obs_timeseries(obs_map[sid])
            df_obs = df_obs.loc[df_wrf.index.min():df_wrf.index.max()]

        if not df_obs.empty:
            data_raw[sid] = {'obs': df_obs, 'wrf': df_wrf}
        plot_single_station(sid, df_obs, df_wrf, DIR_HOURLY_PLOTS, "Hourly")

        df_wrf_roll = calc_rolling_8h(df_wrf)
        df_obs_roll = calc_rolling_8h(df_obs)
        if not df_obs_roll.empty:
            data_rolling[sid] = {'obs': df_obs_roll, 'wrf': df_wrf_roll}
        plot_single_station(sid, df_obs_roll, df_wrf_roll, DIR_ROLLING_PLOTS, "Rolling8h")

        df_wrf_mda8 = calc_mda8_series(df_wrf)
        df_obs_mda8 = calc_mda8_series(df_obs)
        if not df_obs_mda8.empty:
            data_mda8[sid] = {'obs': df_obs_mda8, 'wrf': df_wrf_mda8}
        plot_single_station(sid, df_obs_mda8, df_wrf_mda8, DIR_MDA8_PLOTS, "MDA8")

    if data_raw:
        plot_statistics_summary(data_raw, DIR_STATS, "Raw_Hourly")
    if data_rolling:
        plot_statistics_summary(data_rolling, DIR_STATS, "Rolling_8h")
    if data_mda8:
        plot_statistics_summary(data_mda8, DIR_STATS, "MDA8")

    print("\nTasks completed. Check Overall_Stats for separated plots and comprehensive CSV.")


if __name__ == "__main__":
    main()
