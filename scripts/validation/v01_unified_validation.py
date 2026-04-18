import os
import re
import sys
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
from scipy import stats
from netCDF4 import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure
from scripts.validation.hourly_o3_emery_utils import (
    EMERY_HOURLY_O3_COLUMNS,
    calc_hourly_o3_emery_metrics,
    format_hourly_o3_stats_text,
    is_emery_hourly_o3_context,
)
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
    station_tag_label,
    station_timeseries_ylim,
    station_series_title,
)

# 引入 WRF 和 Cartopy 相关库 (用于网格验证)
try:
    from wrf import getvar, ALL_TIMES, get_cartopy, cartopy_xlim, cartopy_ylim
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
except ImportError:
    print("Warning: wrf-python or cartopy not installed. Grid validation (ERA5 part) will fail.")

apply_manuscript_style()

# =============================================================================
# 1. 全局配置中心 (User Configuration)
# =============================================================================
CONFIG = {
    # ------ 路径配置 (请在此处修改文件路径) ------
    "PATHS": {
        # 输出总目录
        "OUT_ROOT": ensure_dir(PATHS["results_validation_root"] / "unified_validation_results"),

        # [任务1] 网格验证输入文件
        "WRFOUT_FILE_D02": str(PATHS["wrf_d02_file"]),
        "ERA5_FILE_D02": str(PATHS["era5_on_wrf_d02"]),
        "WRFOUT_FILE_D01": str(PATHS["wrf_d01_file"]),
        "ERA5_FILE_D01": str(PATHS["era5_on_wrf_d01"]),

        # [任务2] 站点验证输入目录
        "OBS_DIR": PATHS["obs_prd_utc_dir"],
        "WRF_STATION_DIR": PATHS["wrf_station_prd_dir"],
    },

    # ------ 时间设置 (仅影响网格验证的切片) ------
    "TIME": {
        "VALID_START": np.datetime64("2025-09-18T06:00:00"),
        "VALID_END": np.datetime64("2025-09-27T18:00:00"),
    },

    # ------ 站点验证变量设置 ------
    "STATION_VAR": "o3",  # 目标变量 (如 o3, no2, PM2_5_DRY)
    "STATION_UNIT": "($\\mu g/m^3$)",

    # 站点观测文件列名重映射
    "OBS_RENAME_MAP": {
        "O3": "o3", "NO2": "no2", "SO2": "so2",
        "CO": "co", "PM10": "PM10", "PM2.5": "PM2_5_DRY",
    }
}


# =============================================================================
# 2. 公共工具函数 (Shared Utilities)
# =============================================================================

def ensure_dir(path):
    """确保目录存在"""
    Path(path).mkdir(parents=True, exist_ok=True)


def calc_metrics(mod, obs):
    """
    统一计算统计指标: Bias, RMSE, NMB, NME, IOA, R, R2
    """
    m = np.asarray(mod).flatten()
    o = np.asarray(obs).flatten()

    # 删除无效值
    mask = np.isfinite(m) & np.isfinite(o)
    m = m[mask]
    o = o[mask]

    # 初始化空结果
    metrics = {k: np.nan for k in ["Bias", "RMSE", "NMB", "NME", "IOA", "R", "R2"]}

    if len(m) < 2:
        return metrics

    # 基础计算
    mean_o = np.mean(o)
    mean_m = np.mean(m)
    diff = m - o

    # 误差指标
    metrics["Bias"] = np.mean(diff)
    metrics["RMSE"] = np.sqrt(np.mean(diff ** 2))

    # 归一化指标
    if abs(mean_o) > 1e-10:
        metrics["NMB"] = (np.sum(diff) / np.sum(o)) * 100
        metrics["NME"] = (np.sum(np.abs(diff)) / np.sum(o)) * 100

    # 相关性 R
    r_val, _ = stats.pearsonr(m, o)
    metrics["R"] = r_val
    metrics["R2"] = r_val ** 2

    # 一致性指数 IOA
    numerator = np.sum(diff ** 2)
    denominator = np.sum((np.abs(m - mean_o) + np.abs(o - mean_o)) ** 2)
    if denominator > 1e-10:
        metrics["IOA"] = 1 - (numerator / denominator)

    return metrics


def calc_station_summary_metrics(mod, obs, *, target_var: str, tag: str):
    if is_emery_hourly_o3_context(tag, target_var):
        return calc_hourly_o3_emery_metrics(mod, obs)
    return calc_metrics(mod, obs)


def build_station_scatter_text(metrics, *, target_var: str, tag: str) -> str | None:
    if is_emery_hourly_o3_context(tag, target_var):
        return format_hourly_o3_stats_text(metrics)
    if np.isfinite(metrics.get("R", np.nan)):
        return f"R = {metrics['R']:.2f}"
    return None


# =============================================================================
# 3. 模块 A: WRF vs ERA5 网格验证 (Grid Validation)
# =============================================================================

class GridValidator:
    def __init__(self, config, *, domain_name, wrf_path, era_path, out_subdir):
        self.cfg = config
        self.domain_name = domain_name
        self.wrf_path = Path(wrf_path)
        self.era_path = Path(era_path)
        self.out_dir = self.cfg["PATHS"]["OUT_ROOT"] / out_subdir
        ensure_dir(self.out_dir)

    def _to_datetime64_from_wrf(self, times_da):
        t = np.array(times_da)
        t = np.array([str(x) for x in t])
        t = np.array([x.replace("_", "T") for x in t], dtype="datetime64[ns]")
        return t

    def _align_time(self, wrf_ds, era_ds):
        wrf_t = wrf_ds["time"].values.astype("datetime64[ns]")
        era_t = era_ds["time"].values.astype("datetime64[ns]")
        common = np.intersect1d(wrf_t, era_t)
        if common.size == 0:
            raise RuntimeError("No overlapping times between WRF and ERA5.")
        return wrf_ds.sel(time=common), era_ds.sel(time=common)

    def _save_ts_plot(self, time, w, e, ylabel, title, filename, metrics, ylim=None):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        plot_validation_timeseries(
            ax,
            time,
            w,
            e,
            model_label="WRF-Chem",
            reference_label="ERA5",
            ylabel=ylabel,
            title=title,
            xlabel="Time (UTC)",
            ylim=ylim,
        )
        finalize_validation_layout(fig, kind="timeseries")
        save_figure(fig, self.out_dir / filename, dpi=300, tight=False)

        lower_bound = 0.0 if ylabel in {"m/s", "mm/h"} else None
        model_lower, model_upper, _ = build_rmse_band(w, e, lower_bound=lower_bound)
        ci_name = Path(filename).with_name(Path(filename).stem + "_CI.png")
        fig_ci, ax_ci = plt.subplots(figsize=(9, 4.5))
        plot_validation_timeseries(
            ax_ci,
            time,
            w,
            e,
            model_label="WRF-Chem",
            reference_label="ERA5",
            ylabel=ylabel,
            title=title,
            xlabel="Time (UTC)",
            model_lower=model_lower,
            model_upper=model_upper,
            ylim=ylim,
        )
        finalize_validation_layout(fig_ci, kind="timeseries")
        save_figure(fig_ci, self.out_dir / ci_name, dpi=300, tight=False)

    def _plot_map(self, lon, lat, data, p0, title, unit, filename, cmap, vmin=None, vmax=None):
        wrf_proj = get_cartopy(p0)
        fig = plt.figure(figsize=(8, 8))
        ax = plt.axes(projection=wrf_proj)
        map_fontsize = 20

        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.8)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.5)
        ax.set_xlim(cartopy_xlim(p0))
        ax.set_ylim(cartopy_ylim(p0))

        data_values = np.asarray(data)
        if cmap == "RdBu_r" and vmin is None and vmax is None:
            lim = np.nanmax(np.abs(data_values))
            if np.isfinite(lim) and lim > 0:
                vmin, vmax = -lim, lim

        m = ax.pcolormesh(
            lon,
            lat,
            data_values,
            transform=ccrs.PlateCarree(),
            shading="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )

        ax.set_title(title, fontsize=map_fontsize, fontweight="bold", pad=18)

        # Gridlines
        gl = add_outside_map_ticks(
            ax,
            fontsize=map_fontsize,
            xpadding=8,
            ypadding=8,
        )
        lon_values = np.asarray(lon, dtype=float)
        lat_values = np.asarray(lat, dtype=float)
        lon_min = np.nanmin(lon_values)
        lon_max = np.nanmax(lon_values)
        lat_min = np.nanmin(lat_values)
        lat_max = np.nanmax(lat_values)
        lon_span = lon_max - lon_min
        lat_span = lat_max - lat_min
        lon_step = 5 if lon_span > 10 else 2
        lat_step = 5 if lat_span > 10 else 2
        gl.xlocator = mticker.FixedLocator(
            np.arange(np.floor(lon_min / lon_step) * lon_step, lon_max + lon_step, lon_step)
        )
        gl.ylocator = mticker.FixedLocator(
            np.arange(np.floor(lat_min / lat_step) * lat_step, lat_max + lat_step, lat_step)
        )

        add_right_colorbar(fig, ax, m, label=unit, fontsize=map_fontsize)
        save_figure(fig, self.out_dir / filename, dpi=300)

    def run(self):
        print(f"\n--- Starting Grid Validation ({self.domain_name}: WRF vs ERA5) ---")
        wrf_path = self.wrf_path
        era_path = self.era_path

        if not wrf_path.exists():
            print(f"Error: WRF file not found: {wrf_path}")
            return
        if not era_path.exists():
            print(f"Error: ERA5-on-WRF file not found: {era_path}")
            return

        # 1. 读取 WRF 数据
        nc = Dataset(str(wrf_path))
        wrf_times = self._to_datetime64_from_wrf(getvar(nc, "Times", timeidx=ALL_TIMES))
        p0 = getvar(nc, "T2", timeidx=0)  # 投影参考

        # 提取变量
        t2 = getvar(nc, "T2", timeidx=ALL_TIMES)
        u10 = getvar(nc, "U10", timeidx=ALL_TIMES)
        v10 = getvar(nc, "V10", timeidx=ALL_TIMES)
        rain = getvar(nc, "RAINC", timeidx=ALL_TIMES) + getvar(nc, "RAINNC", timeidx=ALL_TIMES)
        slp = getvar(nc, "slp", timeidx=ALL_TIMES)
        lat = getvar(nc, "XLAT", timeidx=0)
        lon = getvar(nc, "XLONG", timeidx=0)

        wrf = xr.Dataset(
            {
                "T2": (("time", "south_north", "west_east"), np.asarray(t2)),
                "U10": (("time", "south_north", "west_east"), np.asarray(u10)),
                "V10": (("time", "south_north", "west_east"), np.asarray(v10)),
                "RAIN": (("time", "south_north", "west_east"), np.asarray(rain)),
                "SLP": (("time", "south_north", "west_east"), np.asarray(slp)),
            },
            coords={
                "time": wrf_times,
                "XLAT": (("south_north", "west_east"), np.asarray(lat)),
                "XLONG": (("south_north", "west_east"), np.asarray(lon)),
            }
        )

        # WRF 衍生变量计算
        wrf["T2C"] = wrf["T2"] - 273.15
        wrf["WS10"] = np.sqrt(wrf["U10"] ** 2 + wrf["V10"] ** 2)

        # 降水率计算 (Accumulated -> Rate mm/h)
        dt_hours = (wrf.time.diff("time") / np.timedelta64(1, "h")).astype(float)
        p_step = wrf["RAIN"].diff("time").where(lambda x: x >= 0)
        wrf["P_RATE"] = (p_step / dt_hours).reindex(time=wrf.time[1:])

        # 2. 读取 ERA5 数据
        era = xr.open_dataset(str(era_path))
        era["T2C"] = era["t2m"] - 273.15
        era["WS10"] = np.sqrt(era["u10"] ** 2 + era["v10"] ** 2)
        era["SLP"] = era["msl"] / 100.0
        era["TPMM"] = era["tp"] * 1000.0

        # ERA5 降水率逻辑
        probe = era["TPMM"].isel(south_north=era.dims["south_north"] // 2, west_east=era.dims["west_east"] // 2)
        is_accum = (probe.diff("time") >= 0).mean() > 0.95
        if is_accum:
            era["P_RATE"] = era["TPMM"].diff("time")
        else:
            era["P_RATE"] = era["TPMM"]
        era["P_RATE"] = era["P_RATE"].where(era["P_RATE"] >= 0)

        # 3. 对齐与切片
        wrf, era = self._align_time(wrf, era)
        t_slice = slice(self.cfg["TIME"]["VALID_START"], self.cfg["TIME"]["VALID_END"])
        wrf = wrf.sel(time=t_slice)
        era = era.sel(time=t_slice)

        # 降水单独对齐（因 diff 操作可能少一个时次）
        wrf_p, era_p = self._align_time(
            wrf[["P_RATE"]].dropna("time", how="all"),
            era[["P_RATE"]].dropna("time", how="all"),
        )

        # 4. 生成时序图与 CSV 统计
        metrics_list = []

        def process_var(var_name, w_da, e_da, unit, desc):
            w_mean = w_da.mean(("south_north", "west_east"), skipna=True).values
            e_mean = e_da.mean(("south_north", "west_east"), skipna=True).values
            stats_res = calc_metrics(w_mean, e_mean)

            # 保存时序图
            self._save_ts_plot(
                w_da.time.values,
                w_mean,
                e_mean,
                unit,
                grid_timeseries_title(var_name),
                f"TS_{var_name}.png",
                stats_res,
                grid_timeseries_ylim(var_name),
            )

            row = {"variable": var_name}
            row.update(stats_res)
            metrics_list.append(row)

            # 返回空间矩阵用于画图
            bias_map = (w_da - e_da).mean("time")
            rmse_map = np.sqrt(((w_da - e_da) ** 2).mean("time"))
            return bias_map, rmse_map

        # 执行各变量处理
        # T2
        t2_bias, t2_rmse = process_var("T2C", wrf["T2C"], era["T2C"], "°C", "Temperature")
        self._plot_map(lon, lat, t2_bias, p0, grid_map_title("Bias", "T2"), "°C", "MAP_Bias_T2.png", "RdBu_r")
        self._plot_map(lon, lat, t2_rmse, p0, grid_map_title("RMSE", "T2"), "°C", "MAP_RMSE_T2.png", "viridis")

        # WS10
        ws_bias, ws_rmse = process_var("WS10", wrf["WS10"], era["WS10"], "m/s", "Wind Speed")
        self._plot_map(lon, lat, ws_bias, p0, grid_map_title("Bias", "WS10"), "m/s", "MAP_Bias_WS10.png", "RdBu_r")
        self._plot_map(lon, lat, ws_rmse, p0, grid_map_title("RMSE", "WS10"), "m/s", "MAP_RMSE_WS10.png", "viridis")

        # SLP
        slp_bias, slp_rmse = process_var("SLP", wrf["SLP"], era["SLP"], "hPa", "SLP")
        self._plot_map(lon, lat, slp_bias, p0, grid_map_title("Bias", "SLP"), "hPa", "MAP_Bias_SLP.png", "RdBu_r")
        self._plot_map(lon, lat, slp_rmse, p0, grid_map_title("RMSE", "SLP"), "hPa", "MAP_RMSE_SLP.png", "viridis")

        # Precip
        pr_bias, pr_rmse = process_var("P_RATE", wrf_p["P_RATE"], era_p["P_RATE"], "mm/h", "Precip Rate")
        self._plot_map(
            lon,
            lat,
            pr_bias,
            p0,
            grid_map_title("Bias", "Pr"),
            "mm/h",
            "MAP_Bias_Pr.png",
            "RdBu_r",
            vmin=-5,
            vmax=5,
        )
        self._plot_map(
            lon,
            lat,
            pr_rmse,
            p0,
            grid_map_title("RMSE", "Pr"),
            "mm/h",
            "MAP_RMSE_Pr.png",
            "viridis",
            vmin=0,
            vmax=10,
        )

        # 保存 CSV
        pd.DataFrame(metrics_list).round(4).to_csv(self.out_dir / "metrics_grid_summary.csv", index=False)
        print(f"Grid validation finished. Output: {self.out_dir}")


# =============================================================================
# 4. 模块 B: WRF vs 站点验证 (Station Validation)
# =============================================================================

class StationValidator:
    def __init__(self, config):
        self.cfg = config
        self.root = self.cfg["PATHS"]["OUT_ROOT"] / "Validation_Station_Obs"
        self.dirs = {
            "hourly": self.root / "Hourly_Plots",
            "rolling": self.root / "Rolling8h_Plots",
            "mda8": self.root / "MDA8_Plots",
            "stats": self.root / "Overall_Stats"
        }
        for d in self.dirs.values(): ensure_dir(d)

        self.target_var = self.cfg["STATION_VAR"]
        self.unit = self.cfg["STATION_UNIT"]

    def _get_sid(self, filename):
        m = re.match(r"^([0-9A-Za-z]+)_", filename)
        return m.group(1) if m else None

    def _read_obs(self, path):
        """读取观测数据并标准化"""
        df = pd.read_excel(path) if path.suffix in ['.xlsx', '.xls'] else pd.read_csv(path)

        # 查找时间列
        dt_col = next((c for c in df.columns if c.lower() in ["datetime", "time"]), None)
        if not dt_col: return pd.DataFrame()

        df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
        df = df.dropna(subset=[dt_col]).set_index(dt_col).sort_index()
        df = df[~df.index.duplicated(keep='first')]

        # 重命名变量
        rename_map = {k: v for k, v in self.cfg["OBS_RENAME_MAP"].items() if k in df.columns}
        df = df.rename(columns=rename_map)

        if self.target_var in df.columns:
            df[self.target_var] = pd.to_numeric(df[self.target_var], errors="coerce")
            return df[[self.target_var]]
        return pd.DataFrame()

    def _read_wrf(self, path):
        """读取 WRF 站点提取数据"""
        df = pd.read_csv(path)
        if "time" not in df.columns: return pd.DataFrame()

        df["time"] = pd.to_datetime(df["time"], format="%Y-%m-%d_%H:%M:%S", errors="coerce")
        df = df.set_index("time").sort_index()
        df = df[~df.index.duplicated(keep='first')]

        # 确保变量名小写匹配
        cols = {c: c.lower() for c in df.columns}
        df = df.rename(columns=cols)

        if self.target_var in df.columns:
            return df[[self.target_var]]
        return pd.DataFrame()

    def _plot_single_station(self, sid, obs, wrf, out_dir, tag):
        """绘制单个站点时序图"""
        # 对齐数据
        common_idx = obs.index.intersection(wrf.index)
        if common_idx.empty:
            return  # 无重叠数据不画图

        fig, ax = plt.subplots(figsize=(10, 4))
        ylim = station_timeseries_ylim(tag)
        wrf_aligned = wrf.loc[common_idx, self.target_var].values
        obs_aligned = obs.loc[common_idx, self.target_var].values
        plot_validation_timeseries(
            ax,
            wrf.index,
            wrf[self.target_var],
            obs[self.target_var],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit}",
            title=station_series_title(sid, tag),
            xlabel="Time (UTC)",
            model_times=wrf.index,
            reference_times=obs.index,
            ylim=ylim,
        )
        finalize_validation_layout(fig, kind="timeseries")
        save_figure(fig, out_dir / f"{sid}_{tag}.png", dpi=300, tight=False)

        lower_bound = 0.0
        model_lower, model_upper, _ = build_rmse_band(wrf_aligned, obs_aligned, lower_bound=lower_bound)
        band_df = pd.DataFrame(
            {
                "lower": model_lower,
                "upper": model_upper,
            },
            index=common_idx,
        ).reindex(wrf.index)
        fig_ci, ax_ci = plt.subplots(figsize=(10, 4))
        plot_validation_timeseries(
            ax_ci,
            wrf.index,
            wrf[self.target_var],
            obs[self.target_var],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit}",
            title=station_series_title(sid, tag),
            xlabel="Time (UTC)",
            model_times=wrf.index,
            reference_times=obs.index,
            model_lower=band_df["lower"].values,
            model_upper=band_df["upper"].values,
            ylim=ylim,
        )
        finalize_validation_layout(fig_ci, kind="timeseries")
        save_figure(fig_ci, out_dir / f"{sid}_{tag}_CI.png", dpi=300, tight=False)

    def _plot_summary(self, data_dict, tag):
        """绘制区域平均和散点图"""
        all_obs, all_wrf = [], []
        obs_means, wrf_means = [], []
        station_obs_means, station_wrf_means = [], []

        # 聚合数据
        for sid, d in data_dict.items():
            merged = pd.merge(d['obs'], d['wrf'], left_index=True, right_index=True, suffixes=('_o', '_w')).dropna()
            if not merged.empty:
                all_obs.append(merged[f'{self.target_var}_o'].values)
                all_wrf.append(merged[f'{self.target_var}_w'].values)
                obs_means.append(d['obs'])
                wrf_means.append(d['wrf'])
                station_obs_means.append(float(merged[f'{self.target_var}_o'].mean()))
                station_wrf_means.append(float(merged[f'{self.target_var}_w'].mean()))

        if not all_obs: return

        # 1. 总体统计 CSV
        flat_o = np.concatenate(all_obs)
        flat_w = np.concatenate(all_wrf)
        total_stats = calc_station_summary_metrics(flat_w, flat_o, target_var=self.target_var, tag=tag)

        df_stats = pd.DataFrame([total_stats])
        df_stats.insert(0, "variable", f"{self.target_var}_{tag}")
        if is_emery_hourly_o3_context(tag, self.target_var):
            for column in EMERY_HOURLY_O3_COLUMNS:
                if column not in df_stats.columns:
                    df_stats[column] = np.nan
            df_stats = df_stats[EMERY_HOURLY_O3_COLUMNS]
        df_stats.round(4).to_csv(self.dirs["stats"] / f"metrics_comprehensive_{tag}.csv", index=False)

        # 2. 散点图
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        finalize_validation_layout(fig, kind="scatter")
        plot_validation_scatter(
            ax,
            flat_o,
            flat_w,
            xlabel=f"Observed O3 {self.unit}",
            ylabel=f"Simulated O3 {self.unit}",
            title=scatter_title(tag),
            point_color=scatter_color(tag),
            stats_text=build_station_scatter_text(total_stats, target_var=self.target_var, tag=tag),
        )
        save_figure(fig, self.dirs["stats"] / f"Scatter_{tag}.png", dpi=300, tight=False)

        # 2b. 每站一个点的汇总散点图
        if station_obs_means and station_wrf_means:
            station_obs_arr = np.asarray(station_obs_means, dtype=float)
            station_wrf_arr = np.asarray(station_wrf_means, dtype=float)
            station_stats = calc_metrics(station_wrf_arr, station_obs_arr)
            fig_station, ax_station = plt.subplots(figsize=(6.5, 6.5))
            finalize_validation_layout(fig_station, kind="scatter")
            plot_validation_scatter(
                ax_station,
                station_obs_arr,
                station_wrf_arr,
                xlabel=f"Observed O3 {self.unit}",
                ylabel=f"Simulated O3 {self.unit}",
                title=f"Station-mean evaluation of {station_tag_label(tag)}",
                point_color=scatter_color(tag),
                point_size=42,
                point_alpha=0.70,
                stats_text=f"R = {station_stats['R']:.2f}",
            )
            save_figure(fig_station, self.dirs["stats"] / f"Scatter_StationMean_{tag}.png", dpi=300, tight=False)

        # 3. 区域平均时序图
        df_o_mean = pd.concat(obs_means).groupby(level=0).mean()
        df_w_mean = pd.concat(wrf_means).groupby(level=0).mean()
        ylim = station_timeseries_ylim(tag)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        plot_validation_timeseries(
            ax,
            df_w_mean.index,
            df_w_mean[self.target_var],
            df_o_mean[self.target_var],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit}",
            title=regional_series_title(tag),
            xlabel="Time (UTC)",
            model_times=df_w_mean.index,
            reference_times=df_o_mean.index,
            ylim=ylim,
        )
        finalize_validation_layout(fig, kind="timeseries")
        save_figure(fig, self.dirs["stats"] / f"Regional_Mean_TS_{tag}.png", dpi=300, tight=False)

        common_idx = df_w_mean.index.intersection(df_o_mean.index)
        if common_idx.empty:
            return
        model_lower, model_upper, _ = build_rmse_band(
            df_w_mean.loc[common_idx, self.target_var].values,
            df_o_mean.loc[common_idx, self.target_var].values,
            lower_bound=0.0,
        )
        band_df = pd.DataFrame({"lower": model_lower, "upper": model_upper}, index=common_idx).reindex(df_w_mean.index)
        fig_ci, ax_ci = plt.subplots(figsize=(9, 4.5))
        plot_validation_timeseries(
            ax_ci,
            df_w_mean.index,
            df_w_mean[self.target_var],
            df_o_mean[self.target_var],
            model_label="WRF-Chem",
            reference_label="OBS",
            ylabel=f"{self.target_var.upper()} {self.unit}",
            title=regional_series_title(tag),
            xlabel="Time (UTC)",
            model_times=df_w_mean.index,
            reference_times=df_o_mean.index,
            model_lower=band_df["lower"].values,
            model_upper=band_df["upper"].values,
            ylim=ylim,
        )
        finalize_validation_layout(fig_ci, kind="timeseries")
        save_figure(fig_ci, self.dirs["stats"] / f"Regional_Mean_TS_{tag}_CI.png", dpi=300, tight=False)

    def run(self):
        print("\n--- Starting Station Validation (WRF vs OBS) ---")
        wrf_dir = self.cfg["PATHS"]["WRF_STATION_DIR"]
        obs_dir = self.cfg["PATHS"]["OBS_DIR"]

        wrf_files = sorted(list(wrf_dir.glob("*.csv")) + list(wrf_dir.glob("*.xlsx")))
        obs_files = list(obs_dir.glob("*_timeseries.csv")) + list(obs_dir.glob("*_timeseries.xlsx"))

        # 建立 OBS 映射表
        obs_map = {self._get_sid(f.name): f for f in obs_files if self._get_sid(f.name)}

        data_raw = {}
        data_roll = {}
        data_mda8 = {}

        for w_file in wrf_files:
            sid = self._get_sid(w_file.name)
            if not sid or sid not in obs_map:
                continue

            # 读取数据
            df_wrf = self._read_wrf(w_file)
            df_obs = self._read_obs(obs_map[sid])

            if df_wrf.empty or df_obs.empty:
                continue

            # 截取 OBS 到 WRF 时间段
            df_obs = df_obs.loc[df_wrf.index.min():df_wrf.index.max()]

            # --- 处理原始逐小时数据 ---
            data_raw[sid] = {'obs': df_obs, 'wrf': df_wrf}
            self._plot_single_station(sid, df_obs, df_wrf, self.dirs["hourly"], "Hourly")

            # --- 处理 8H 滑动平均数据 ---
            df_w_roll = df_wrf.rolling('8h', min_periods=6).mean().dropna()
            df_o_roll = df_obs.rolling('8h', min_periods=6).mean().dropna()

            if not df_o_roll.empty:
                data_roll[sid] = {'obs': df_o_roll, 'wrf': df_w_roll}
                self._plot_single_station(sid, df_o_roll, df_w_roll, self.dirs["rolling"], "Rolling8h")

            df_w_mda8 = calc_mda8_series(df_wrf)
            df_o_mda8 = calc_mda8_series(df_obs)

            if not df_o_mda8.empty:
                data_mda8[sid] = {'obs': df_o_mda8, 'wrf': df_w_mda8}
                self._plot_single_station(sid, df_o_mda8, df_w_mda8, self.dirs["mda8"], "MDA8")

        # 生成汇总图表
        if data_raw: self._plot_summary(data_raw, "Hourly")
        if data_roll: self._plot_summary(data_roll, "Rolling8h")
        if data_mda8: self._plot_summary(data_mda8, "MDA8")

        print(f"Station validation finished. Output: {self.root}")


# =============================================================================
# 5. 主程序入口
# =============================================================================

def main():
    print("==========================================")
    print("   UNIFIED WRF VALIDATION SYSTEM          ")
    print("==========================================")

    # 1. 初始化
    ensure_dir(CONFIG["PATHS"]["OUT_ROOT"])

    # 2. 运行 WRF vs ERA5 (网格)
    grid_domains = [
        (
            "d02",
            CONFIG["PATHS"]["WRFOUT_FILE_D02"],
            CONFIG["PATHS"]["ERA5_FILE_D02"],
            "Validation_Grid_ERA5",
        ),
        (
            "d01",
            CONFIG["PATHS"]["WRFOUT_FILE_D01"],
            CONFIG["PATHS"]["ERA5_FILE_D01"],
            "Validation_Grid_ERA5_d01",
        ),
    ]
    for domain_name, wrf_path, era_path, out_subdir in grid_domains:
        try:
            grid_val = GridValidator(
                CONFIG,
                domain_name=domain_name,
                wrf_path=wrf_path,
                era_path=era_path,
                out_subdir=out_subdir,
            )
            grid_val.run()
        except Exception as e:
            print(f"!! Grid Validation Failed for {domain_name}: {e}")
            import traceback
            traceback.print_exc()

    # 3. 运行 WRF vs Station (站点)
    try:
        sta_val = StationValidator(CONFIG)
        sta_val.run()
    except Exception as e:
        print(f"!! Station Validation Failed: {e}")
        import traceback
        traceback.print_exc()

    print("\n[All Tasks Completed]")


if __name__ == "__main__":
    main()
