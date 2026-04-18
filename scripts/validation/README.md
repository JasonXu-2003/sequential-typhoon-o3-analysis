# Validation Scripts

## Original Workflows

- `v01_unified_validation.py`
  Unified validation driver for grid meteorology and station O3 evaluation.
- `v03_station_validation_prd_o3.py`
  Legacy station-only validation workflow used for PRD/GBA O3 plots and summary statistics.
- `v02_grid_validation_era5.py`
  Legacy standalone grid validation workflow against ERA5.

## Benchmark-Oriented Workflow

- `v04_emery2017_validation.py`
  Independent validation script used to test Emery et al. (2017) recommendations more comprehensively, including typhoon-center diagnostics.

## Shared Helper

- `hourly_o3_emery_utils.py`
  Small helper used by the original validation scripts so that only the hourly O3 station-summary method changes, while rolling 8 h, MDA8, and meteorological validation remain untouched.

## Hourly O3 Method

The original validation scripts now use the following logic only for hourly station O3 summary statistics:

- `NMB` and `NME` are calculated after filtering observation-model pairs to `OBS >= 80 ug m-3`.
- `R`, `R2`, `Bias`, `RMSE`, and `IOA` still use all valid hourly pairs.
- `R_p_value`, `R_CI_lower`, and `R_CI_upper` are included in the hourly summary CSV outputs.
- Emery goal/criteria columns are added to hourly summary CSV outputs for quick benchmark checking.
