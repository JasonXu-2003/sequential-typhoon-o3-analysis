import xarray as xr

def make_surf(infile, outfile):
    ds = xr.open_dataset(infile, decode_times=False, chunks={"Time": 1})
    out = ds.copy()
    for v in list(out.data_vars):
        if "bottom_top" in out[v].dims:
            out[v] = out[v].isel(bottom_top=0)
    enc = {v: {"zlib": True, "complevel": 4} for v in out.data_vars if out[v].dtype.kind not in ("S","U")}
    out.to_netcdf(outfile, encoding=enc)
    print("wrote", outfile)

make_surf("d01_chem_sfc.nc", "d01_chem_sfc_surf.nc")
make_surf("d02_chem_sfc.nc", "d02_chem_sfc_surf.nc")