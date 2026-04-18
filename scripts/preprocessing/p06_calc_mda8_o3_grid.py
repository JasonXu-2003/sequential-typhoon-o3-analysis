#!/usr/bin/env python3

from __future__ import annotations

import sys
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import Dataset
from wrf import (
    ALL_TIMES,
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

OUTPUT_DIR = ensure_dir(PATHS["results_supplement_root"] / "mda8")

TARGET_DATES_LST = pd.date_range("2025-09-18", "2025-09-27", freq="D")
TZ_OFFSET_HOURS = 8
MIN_VALID_8H = 6
PLOT_WIND = True
WIND_STEP = 6
WIND_SCALE = 150
O3_LEVELS = np.arange(0, 260, 20)
O3_CMAP = "RdBu_r"

DOMAIN_CONFIGS = {
    "d01": {
        "wrf_file": PATHS["wrf_d01_file"],
        "domain_label": "d01",
        "nc_name": "MDA8_O3_d01.nc",
        "figure_name": "Fig3_MDA8_O3_2x5_d01.png",
    },
    "d02": {
        "wrf_file": PATHS["wrf_d02_file"],
        "domain_label": "d02",
        "nc_name": "MDA8_O3_d02.nc",
        "figure_name": "Fig3_MDA8_O3_2x5_d02.png",
        "legacy_figure_name": "Fig3_MDA8_O3_2x5.png",
    },
}


def nearest_time_index(times_utc: pd.DatetimeIndex, target_utc: pd.Timestamp) -> int:
    return int(np.argmin(np.abs(times_utc.values - np.datetime64(target_utc))))


def calc_mda8_o3_grid(ncfile: Dataset) -> xr.DataArray:
    times_utc = pd.to_datetime(extract_times(ncfile, timeidx=ALL_TIMES))

    o3 = getvar(ncfile, "o3", timeidx=ALL_TIMES)[:, 0, :, :]
    p = getvar(ncfile, "P", timeidx=ALL_TIMES)[:, 0, :, :]
    pb = getvar(ncfile, "PB", timeidx=ALL_TIMES)[:, 0, :, :]
    t = getvar(ncfile, "T", timeidx=ALL_TIMES)[:, 0, :, :]

    full_p = p + pb
    full_t = (t + 300.0) * ((full_p / 100000.0) ** 0.2854)
    o3_ugm3 = o3 * (48.0 * full_p) / (8.314 * full_t)

    da = xr.DataArray(
        data=np.asarray(o3_ugm3),
        dims=("time", "south_north", "west_east"),
        coords={"time": times_utc},
        name="O3_ugm3",
        attrs={
            "units": "ug m-3",
            "description": "Surface ozone converted from WRF-Chem o3",
        },
    )

    da_local = da.assign_coords(time=da.time + np.timedelta64(TZ_OFFSET_HOURS, "h"))
    o3_8h = da_local.rolling(time=8, min_periods=MIN_VALID_8H).mean()
    mda8_local = o3_8h.resample(time="1D").max()

    mda8_local.name = "MDA8_O3"
    mda8_local.attrs["units"] = "ug m-3"
    mda8_local.attrs["day_definition"] = "Local day (UTC+8)"
    mda8_local.attrs["local_time_offset_hours"] = TZ_OFFSET_HOURS
    return mda8_local


def plot_mda8_panel(
    ncfile: Dataset,
    mda8_local: xr.DataArray,
    *,
    save_target: Path,
    domain_label: str,
) -> None:
    demo = getvar(ncfile, "T2", timeidx=0)
    proj = get_cartopy(demo)
    xlims = cartopy_xlim(demo)
    ylims = cartopy_ylim(demo)

    u_demo = getvar(ncfile, "U10", timeidx=0)
    lats, lons = latlon_coords(u_demo)
    times_utc = pd.to_datetime(extract_times(ncfile, timeidx=ALL_TIMES))

    fig = plt.figure(figsize=(20, 8))
    axes = [fig.add_subplot(2, 5, i + 1, projection=proj) for i in range(10)]
    last_cf = None

    for i, day_lst in enumerate(TARGET_DATES_LST):
        ax = axes[i]
        try:
            da_day = mda8_local.sel(time=day_lst)
        except Exception:
            da_day = mda8_local.sel(time=day_lst, method="nearest")

        last_cf = ax.contourf(
            to_np(lons),
            to_np(lats),
            da_day.values,
            levels=O3_LEVELS,
            cmap=O3_CMAP,
            transform=ccrs.PlateCarree(),
            extend="both",
        )

        if PLOT_WIND:
            target_utc = pd.Timestamp(day_lst.date()) + pd.Timedelta(hours=6)
            tidx = nearest_time_index(times_utc, target_utc)
            u10 = getvar(ncfile, "U10", timeidx=tidx)
            v10 = getvar(ncfile, "V10", timeidx=tidx)
            skip = (slice(None, None, WIND_STEP), slice(None, None, WIND_STEP))
            ax.quiver(
                to_np(lons)[skip],
                to_np(lats)[skip],
                to_np(u10)[skip],
                to_np(v10)[skip],
                transform=ccrs.PlateCarree(),
                scale=WIND_SCALE,
                width=0.003,
                color="k",
            )

        ax.add_feature(cfeature.COASTLINE, lw=0.8)
        ax.add_feature(cfeature.BORDERS, lw=0.5, linestyle=":")
        ax.set_xlim(xlims)
        ax.set_ylim(ylims)
        add_outside_map_ticks(
            ax,
            show_left=(i % 5 == 0),
            show_bottom=(i // 5 == 1),
            xpadding=6,
            ypadding=6,
        )
        ax.set_title(
            day_lst.strftime("%Y-%m-%d"),
            fontsize=14,
            fontweight="bold",
            pad=8,
        )

    fig.subplots_adjust(bottom=0.20, wspace=0.10, hspace=0.10)
    cax = fig.add_axes([0.15, 0.06, 0.70, 0.03])
    cbar = fig.colorbar(last_cf, cax=cax, orientation="horizontal", extend="both")
    cbar.set_label("MDA8 O$_3$ ($\\mu g\\,m^{-3}$)")

    png_path, pdf_path = save_figure(fig, save_target, dpi=300)
    print(f"[{domain_label}] saved {png_path}")
    print(f"[{domain_label}] saved {pdf_path}")


def run_domain(domain_key: str, config: dict[str, str | Path]) -> None:
    wrf_file = Path(config["wrf_file"])
    domain_label = str(config["domain_label"])
    save_target = OUTPUT_DIR / str(config["figure_name"])
    nc_target = OUTPUT_DIR / str(config["nc_name"])

    print(f"[{domain_label}] reading {wrf_file}")
    ncfile = Dataset(wrf_file)
    try:
        mda8_local = calc_mda8_o3_grid(ncfile)
        mda8_local.to_netcdf(nc_target)
        print(f"[{domain_label}] saved {nc_target}")
        plot_mda8_panel(
            ncfile,
            mda8_local,
            save_target=save_target,
            domain_label=domain_label,
        )
        legacy_name = config.get("legacy_figure_name")
        if legacy_name:
            legacy_target = OUTPUT_DIR / str(legacy_name)
            plot_mda8_panel(
                ncfile,
                mda8_local,
                save_target=legacy_target,
                domain_label=domain_label,
            )
    finally:
        ncfile.close()


def main() -> None:
    for domain_key, config in DOMAIN_CONFIGS.items():
        run_domain(domain_key, config)


if __name__ == "__main__":
    main()
