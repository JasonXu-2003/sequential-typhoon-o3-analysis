import argparse
import os
import sys
from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt

from netCDF4 import Dataset
from wrf import (
    getvar, ALL_TIMES,
    get_cartopy, cartopy_xlim, cartopy_ylim
)

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy import stats  # 用于计算更详细的统计量

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir
from plotting import add_outside_map_ticks, apply_manuscript_style, save_figure
from validation_plot_utils import (
    add_right_colorbar,
    build_rmse_band,
    finalize_validation_layout,
    grid_map_title,
    grid_timeseries_title,
    grid_timeseries_ylim,
    plot_validation_timeseries,
)

parser = argparse.ArgumentParser(description="Validate WRF domain output against ERA5.")
parser.add_argument("--domain", choices=["d01", "d02"], default="d02")
args = parser.parse_args()

DOMAIN = args.domain
WRFOUT_D02 = str(PATHS[f"wrf_{DOMAIN}_file"])
ERA5_ON_WRF = str(PATHS[f"era5_on_wrf_{DOMAIN}"])
OUT_DIR = str(ensure_dir(PATHS["results_validation_root"] / f"validation_{DOMAIN}_era5"))
apply_manuscript_style()

# 验证时段（UTC）
VALID_START = np.datetime64("2025-09-18T06:00:00")
VALID_END = np.datetime64("2025-09-27T18:00:00")

# 台风中心识别
EDGE_CROP_N = 5

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def to_datetime64_from_wrf_times(times_da):
    t = np.array(times_da)
    t = np.array([str(x) for x in t])
    t = np.array([x.replace("_", "T") for x in t], dtype="datetime64[ns]")
    return t


def align_by_common_time(wrf_ds, era_ds):
    wrf_t = wrf_ds["time"].values.astype("datetime64[ns]")
    era_t = era_ds["time"].values.astype("datetime64[ns]")
    common = np.intersect1d(wrf_t, era_t)
    if common.size == 0:
        raise RuntimeError("No overlapping times between WRF and ERA5-on-WRFgrid.")
    return wrf_ds.sel(time=common), era_ds.sel(time=common), common

#  计算验证指标

def calc_stats(mod, obs):
    m = np.asarray(mod).flatten()
    o = np.asarray(obs).flatten()

    # 删除无效值
    mask = np.isfinite(m) & np.isfinite(o)
    m = m[mask]
    o = o[mask]

    if len(m) < 2:
        return {k: np.nan for k in ["Bias", "RMSE", "NMB", "NME", "IOA", "R", "R2"]}

    # 基础统计量
    mean_o = np.mean(o)
    mean_m = np.mean(m)

    # 误差指标
    diff = m - o
    bias = np.mean(diff)
    rmse = np.sqrt(np.mean(diff ** 2))

    # 归一化指标
    if abs(mean_o) > 1e-10:
        nmb = (np.sum(diff) / np.sum(o)) * 100  # %
        nme = (np.sum(np.abs(diff)) / np.sum(o)) * 100  # %
    else:
        nmb = np.nan
        nme = np.nan

    # 相关性指标
    # Pearson R
    r, _ = stats.pearsonr(m, o)
    r2 = r ** 2

    #  IOA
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
        "R": r,
        "R2": r2
    }

# 时间序列图
def save_ts_plot(time, w, e, ylabel, title, out_png, stats_dict=None, ylim=None):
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
    save_figure(fig, out_png, dpi=300, tight=False)

    if stats_dict is None:
        return

    lower_bound = 0.0 if ylabel in {"m/s", "mm/h"} else None
    model_lower, model_upper, _ = build_rmse_band(w, e, lower_bound=lower_bound)
    ci_target = Path(out_png).with_name(Path(out_png).stem + "_CI.png")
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
    save_figure(fig_ci, ci_target, dpi=300, tight=False)


def crop_edges(a2d, n):
    if n <= 0: return a2d
    return a2d[n:-n, n:-n]


def idx_in_cropped(i_c, j_c, n):
    return (i_c + n, j_c + n)


# 空间验证
def spatial_metrics(w3, e3):
    bias_map = (w3 - e3).mean("time")
    rmse_map = np.sqrt(((w3 - e3) ** 2).mean("time"))
    return bias_map, rmse_map


def plot_map_wrfproj(
        lon2d, lat2d, field2d,
        p0,
        title, cbar_label, out_png,
        vmin=None, vmax=None,
        cmap=None
):
    wrf_proj = get_cartopy(p0)
    xlims = cartopy_xlim(p0)
    ylims = cartopy_ylim(p0)

    fig = plt.figure(figsize=(8.5, 8.5))
    ax = plt.axes(projection=wrf_proj)

    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.6)

    ax.set_xlim(xlims)
    ax.set_ylim(ylims)

    m = ax.pcolormesh(
        lon2d, lat2d, field2d,
        transform=ccrs.PlateCarree(),
        shading="auto",
        vmin=vmin, vmax=vmax,
        cmap=cmap
    )

    ax.set_title(title, fontsize=16, pad=12)

    add_outside_map_ticks(ax)

    add_right_colorbar(fig, ax, m, label=cbar_label)

    save_figure(fig, out_png, dpi=300)


# 数据读处
ensure_dir(OUT_DIR)

if not os.path.exists(WRFOUT_D02):
    raise FileNotFoundError(f"WRF file not found: {WRFOUT_D02}")
if not os.path.exists(ERA5_ON_WRF):
    raise FileNotFoundError(f"ERA5-on-WRF file not found: {ERA5_ON_WRF}")

nc = Dataset(WRFOUT_D02)
wrf_times = getvar(nc, "Times", timeidx=ALL_TIMES)
wrf_time64 = to_datetime64_from_wrf_times(wrf_times)
p0 = getvar(nc, "T2", timeidx=0)

# 读取变量
T2 = getvar(nc, "T2", timeidx=ALL_TIMES)
U10 = getvar(nc, "U10", timeidx=ALL_TIMES)
V10 = getvar(nc, "V10", timeidx=ALL_TIMES)
RAIN = getvar(nc, "RAINC", timeidx=ALL_TIMES) + getvar(nc, "RAINNC", timeidx=ALL_TIMES)
SLP = getvar(nc, "slp", timeidx=ALL_TIMES)
XLAT = getvar(nc, "XLAT", timeidx=0)
XLONG = getvar(nc, "XLONG", timeidx=0)

wrf = xr.Dataset(
    {
        "T2": (("time", "south_north", "west_east"), np.asarray(T2)),
        "U10": (("time", "south_north", "west_east"), np.asarray(U10)),
        "V10": (("time", "south_north", "west_east"), np.asarray(V10)),
        "RAIN": (("time", "south_north", "west_east"), np.asarray(RAIN)),
        "SLP": (("time", "south_north", "west_east"), np.asarray(SLP)),
    },
    coords={
        "time": wrf_time64,
        "XLAT": (("south_north", "west_east"), np.asarray(XLAT)),
        "XLONG": (("south_north", "west_east"), np.asarray(XLONG)),
    }
)

wrf["T2C"] = wrf["T2"] - 273.15
wrf["WS10"] = np.sqrt(wrf["U10"] ** 2 + wrf["V10"] ** 2)

# WRF 降水处理
dt_hours = (wrf.time.diff("time") / np.timedelta64(1, "h")).astype(float)
dt_hours = dt_hours.reindex(time=wrf.time[1:])
wrf["P_STEP_MM"] = wrf["RAIN"].diff("time")
wrf["P_STEP_MM"] = wrf["P_STEP_MM"].where(wrf["P_STEP_MM"] >= 0)
wrf["P_RATE"] = wrf["P_STEP_MM"] / dt_hours

# 读取 ERA5
era = xr.open_dataset(ERA5_ON_WRF)
lat2d = wrf["XLAT"].values
lon2d = wrf["XLONG"].values

era["T2C"] = era["t2m"] - 273.15
era["WS10"] = np.sqrt(era["u10"] ** 2 + era["v10"] ** 2)
era["SLP"] = era["msl"] / 100.0
era["TPMM"] = era["tp"] * 1000.0

# ERA5 降水逻辑判断
probe = era["TPMM"].isel(south_north=era.dims["south_north"] // 2, west_east=era.dims["west_east"] // 2)
inc_ratio = float((probe.diff("time") >= 0).mean().values)
if inc_ratio > 0.95:
    era["P_RATE"] = era["TPMM"].diff("time")
else:
    era["P_RATE"] = era["TPMM"]
era["P_RATE"] = era["P_RATE"].where(era["P_RATE"] >= 0)

# 对齐与切片
wrf, era, _ = align_by_common_time(wrf, era)
wrf = wrf.sel(time=slice(VALID_START, VALID_END))
era = era.sel(time=slice(VALID_START, VALID_END))

wrf_p = wrf[["P_RATE"]].dropna("time", how="all")
era_p = era[["P_RATE"]].dropna("time", how="all")
wrf_p, era_p, _ = align_by_common_time(wrf_p, era_p)


# 全域平均计算指标画图
def domain_mean(ds, var):
    return ds[var].mean(("south_north", "west_east"), skipna=True)

# 平均时间序列
ts = pd.DataFrame(index=pd.to_datetime(wrf.time.values))
ts["T2C_WRF"] = domain_mean(wrf, "T2C").values
ts["T2C_ERA5"] = domain_mean(era, "T2C").values
ts["WS10_WRF"] = domain_mean(wrf, "WS10").values
ts["WS10_ERA5"] = domain_mean(era, "WS10").values
ts["SLP_WRF"] = domain_mean(wrf, "SLP").values
ts["SLP_ERA5"] = domain_mean(era, "SLP").values

ts_p = pd.DataFrame(index=pd.to_datetime(wrf_p.time.values))
ts_p["P_RATE_WRF"] = domain_mean(wrf_p, "P_RATE").values
ts_p["P_RATE_ERA5"] = domain_mean(era_p, "P_RATE").values

metrics_list = []
vars_to_plot = [
    ("T2C", ts, "T2C_WRF", "T2C_ERA5", "°C", grid_timeseries_title("T2C")),
    ("WS10", ts, "WS10_WRF", "WS10_ERA5", "m/s", grid_timeseries_title("WS10")),
    ("SLP", ts, "SLP_WRF", "SLP_ERA5", "hPa", grid_timeseries_title("SLP")),
    ("P_RATE", ts_p, "P_RATE_WRF", "P_RATE_ERA5", "mm/h", grid_timeseries_title("P_RATE")),
]

for varname, df, wcol, ecol, unit, title in vars_to_plot:
    # 计算统计量
    w_vals = df[wcol].values
    e_vals = df[ecol].values
    s = calc_stats(w_vals, e_vals)

    row = {"variable": varname}
    row.update(s)
    metrics_list.append(row)

    out_name = os.path.join(OUT_DIR, f"TS_{varname}.png")
    save_ts_plot(df.index, w_vals, e_vals, unit, title, out_name, s, grid_timeseries_ylim(varname))

# 保存统计
stats_df = pd.DataFrame(metrics_list)
cols_order = ["variable", "R", "R2", "IOA", "Bias", "RMSE", "NMB", "NME"]
stats_df = stats_df[cols_order]
stats_df.to_csv(os.path.join(OUT_DIR, "metrics_comprehensive.csv"), index=False, float_format="%.4f")


# 空间验证图
bias_t2, rmse_t2 = spatial_metrics(wrf["T2C"], era["T2C"])
bias_ws, rmse_ws = spatial_metrics(wrf["WS10"], era["WS10"])
bias_slp, rmse_slp = spatial_metrics(wrf["SLP"], era["SLP"])
bias_pr, rmse_pr = spatial_metrics(wrf_p["P_RATE"], era_p["P_RATE"])


plot_map_wrfproj(lon2d, lat2d, bias_t2.values, p0, grid_map_title("Bias", "T2"), "°C",
                 os.path.join(OUT_DIR, "MAP_bias_T2C_wrfproj.png"), cmap="RdBu_r")
plot_map_wrfproj(lon2d, lat2d, rmse_t2.values, p0, grid_map_title("RMSE", "T2"), "°C",
                 os.path.join(OUT_DIR, "MAP_rmse_T2C_wrfproj.png"), cmap="viridis")

plot_map_wrfproj(lon2d, lat2d, bias_ws.values, p0, grid_map_title("Bias", "WS10"), "m/s",
                 os.path.join(OUT_DIR, "MAP_bias_WS10_wrfproj.png"), cmap="RdBu_r")
plot_map_wrfproj(lon2d, lat2d, rmse_ws.values, p0, grid_map_title("RMSE", "WS10"), "m/s",
                 os.path.join(OUT_DIR, "MAP_rmse_WS10_wrfproj.png"), cmap="viridis")

plot_map_wrfproj(lon2d, lat2d, bias_slp.values, p0, grid_map_title("Bias", "SLP"), "hPa",
                 os.path.join(OUT_DIR, "MAP_bias_SLP_wrfproj.png"), cmap="RdBu_r")
plot_map_wrfproj(lon2d, lat2d, rmse_slp.values, p0, "RMSE of sea level pressure", "hPa",
                 os.path.join(OUT_DIR, "MAP_rmse_SLP_wrfproj.png"), cmap="viridis")

plot_map_wrfproj(lon2d, lat2d, bias_pr.values, p0, grid_map_title("Bias", "Pr"), "mm/h",
                 os.path.join(OUT_DIR, "MAP_bias_P_wrfproj.png"), cmap="RdBu_r", vmin=-5, vmax=5)
plot_map_wrfproj(lon2d, lat2d, rmse_pr.values, p0, grid_map_title("RMSE", "Pr"), "mm/h",
                 os.path.join(OUT_DIR, "MAP_rmse_P_wrfproj.png"), cmap="viridis", vmin=0, vmax=10)


print(f"Outputs saved to: {OUT_DIR}")
