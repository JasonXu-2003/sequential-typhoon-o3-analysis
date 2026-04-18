import argparse
import sys
from pathlib import Path
import numpy as np
import xarray as xr
from netCDF4 import Dataset
from wrf import getvar
import os
from scipy.interpolate import RegularGridInterpolator

try:
    import xesmf as xe
except ImportError:
    xe = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir

ERA5_INSTANT = str(PATHS["era5_raw_instant"])
ERA5_ACCUM = str(PATHS["era5_raw_accum"])


def parse_args():
    parser = argparse.ArgumentParser(description="Regrid ERA5 fields to a WRF domain.")
    parser.add_argument("--domain", choices=["d01", "d02"], default="d02")
    return parser.parse_args()


ARGS = parse_args()
DOMAIN = ARGS.domain
WRFOUT = str(PATHS[f"wrf_{DOMAIN}_file"])
OUTFILE = str(ensure_dir(PATHS["data_processed_root"]) / f"ERA5_on_WRFgrid_{DOMAIN}_20250917_18_to_20250927_18.nc")


def interpolate_regular_to_wrf_grid(data_array: xr.DataArray, target_lat: np.ndarray, target_lon: np.ndarray) -> xr.DataArray:
    src = data_array
    lat_values = src["lat"].values
    lon_values = src["lon"].values

    values = np.asarray(src.values)
    if lat_values[0] > lat_values[-1]:
        lat_values = lat_values[::-1]
        values = values[:, ::-1, :]
    if lon_values[0] > lon_values[-1]:
        lon_values = lon_values[::-1]
        values = values[:, :, ::-1]

    target_points = np.column_stack([target_lat.ravel(), target_lon.ravel()])
    interpolated = np.full((values.shape[0],) + target_lat.shape, np.nan, dtype=np.float32)

    for tidx in range(values.shape[0]):
        interpolator = RegularGridInterpolator(
            (lat_values, lon_values),
            values[tidx, :, :],
            method="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        interpolated[tidx, :, :] = interpolator(target_points).reshape(target_lat.shape)

    return xr.DataArray(
        interpolated,
        dims=("time", "south_north", "west_east"),
        coords={
            "time": src["time"].values,
            "south_north": np.arange(target_lat.shape[0]),
            "west_east": np.arange(target_lat.shape[1]),
        },
    )


# ERA5 坐标
def normalize_era5_coords(ds: xr.Dataset) -> xr.Dataset:
    rename = {}
    if "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename["longitude"] = "lon"
    # 你这个文件的时间叫 valid_time
    if "valid_time" in ds.coords and "time" not in ds.coords:
        rename["valid_time"] = "time"

    if rename:
        ds = ds.rename(rename)

    # 确保 coord
    if "time" in ds.variables and "time" not in ds.coords:
        ds = ds.set_coords("time")

    # 处理 number expver
    if "number" in ds.dims:
        ds = ds.isel(number=0, drop=True)

    if "expver" in ds.dims and ds.dims["expver"] == 1:
        ds = ds.isel(expver=0, drop=True)

    return ds



# ERA5
era_inst = xr.open_dataset(ERA5_INSTANT)
era_acc  = xr.open_dataset(ERA5_ACCUM)

era_inst = normalize_era5_coords(era_inst)
era_acc  = normalize_era5_coords(era_acc)

# 检查
assert "time" in era_inst.coords, f"instant file missing time coords: {list(era_inst.coords)}"
assert "time" in era_acc.coords,  f"accum file missing time coords: {list(era_acc.coords)}"
assert "lat"  in era_inst.coords and "lon" in era_inst.coords
assert "lat"  in era_acc.coords  and "lon" in era_acc.coords


# 读 WRF 网格
nc_wrf = Dataset(WRFOUT)
xlat = getvar(nc_wrf, "XLAT", timeidx=0)
xlon = getvar(nc_wrf, "XLONG", timeidx=0)

grid_out = xr.Dataset(
    coords={
        "lat": (("south_north", "west_east"), xlat.values),
        "lon": (("south_north", "west_east"), xlon.values),
    }
)

grid_in = xr.Dataset(coords={"lat": era_inst["lat"], "lon": era_inst["lon"]})


out = xr.Dataset()

if xe is not None:
    regridder = xe.Regridder(grid_in, grid_out, method="bilinear", reuse_weights=False)
    print(f"Using xESMF bilinear regridding for {DOMAIN}.")
else:
    regridder = None
    print(f"xESMF not available; using scipy RegularGridInterpolator for {DOMAIN}.")

# 瞬时变量
for var in ["u10", "v10", "t2m", "d2m", "msl"]:
    if var not in era_inst:
        raise KeyError(f"ERA5 instant missing var: {var}. Available={list(era_inst.data_vars)}")
    print(f"Regridding {var}")
    if regridder is not None:
        out[var] = regridder(era_inst[var])
    else:
        out[var] = interpolate_regular_to_wrf_grid(era_inst[var], xlat.values, xlon.values)

# 累计降水
if "tp" not in era_acc:
    raise KeyError(f"ERA5 accum missing var: tp. Available={list(era_acc.data_vars)}")
print("Regridding tp (accumulated precipitation)")
if regridder is not None:
    out["tp"] = regridder(era_acc["tp"])
else:
    out["tp"] = interpolate_regular_to_wrf_grid(era_acc["tp"], xlat.values, xlon.values)



# 统一时间坐标

out = out.assign_coords(time=era_inst["time"])

# 附加 WRF 网格信息
out["XLAT"]  = grid_out["lat"].astype("float32")
out["XLONG"] = grid_out["lon"].astype("float32")

out.attrs["description"] = f"ERA5 regridded to WRF {DOMAIN} grid (bilinear)"
out.attrs["source_era5_instant"] = ERA5_INSTANT
out.attrs["source_era5_accum"]   = ERA5_ACCUM
out.attrs["target_wrf"]          = WRFOUT



# 输出
os.makedirs(os.path.dirname(OUTFILE), exist_ok=True)
encoding = {v: {"zlib": True, "complevel": 4} for v in out.data_vars}

# 裁剪到 WRF 模拟窗口
START = np.datetime64("2025-09-17T18:00:00")
END   = np.datetime64("2025-09-27T18:00:00")

out = out.sel(time=slice(START, END))


print("裁剪后时间：", str(out.time.values[0]), "->", str(out.time.values[-1]), "n=", out.sizes["time"])


out.to_netcdf(OUTFILE, encoding=encoding)

print("输出文件：", OUTFILE)
print("变量：", list(out.data_vars))
print("时间：", str(out.time.values[0]), "->", str(out.time.values[-1]), "n=", out.dims["time"])
