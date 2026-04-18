# Scripts Overview

This directory contains the public-facing analysis code for the sequential typhoon ozone study.

## Entry Points

- `run_all_figures.py`
  Runs the main preprocessing, validation, main-text figures, and selected supplement products in sequence.
- `validation/v01_unified_validation.py`
  Main validation entry point for the original project workflow.
- `validation/v03_station_validation_prd_o3.py`
  Standalone station-comparison workflow focused on PRD/GBA surface O3.
- `validation/v04_emery2017_validation.py`
  Independent benchmark-oriented validation workflow used to test Emery-style metrics without replacing the original scripts.

## Directory Roles

- `main/`
  Main-text figure scripts used in the manuscript narrative. Files are ordered as `m01` to `m07`.
- `validation/`
  WRF-vs-ERA5 and WRF-vs-observation evaluation code. Workflow-facing scripts use `v01` to `v04`, while shared helpers keep descriptive utility names.
- `preprocessing/`
  Data preparation helpers, including ERA5 regridding and station preprocessing. Files are ordered as `p01` to `p06`.
- `supplement/`
  Supplementary analyses that support interpretation but are not required for the core figure set. Files are ordered as `s01` to `s12`.

## Validation Note

The original validation scripts now apply an Emery-style hourly O3 summary method only to the hourly station evaluation:

- Hourly O3 `NMB` and `NME` use an `80 ug m-3` cutoff, corresponding approximately to the `40 ppb` recommendation in Emery et al. (2017).
- Hourly O3 `R` is still calculated from all valid hourly pairs.
- A Fisher-z `95%` confidence interval is reported for hourly O3 `R`.
- Rolling 8 h, MDA8, and meteorological/grid validation logic remain unchanged.

This keeps the legacy workflows intact while making the hourly O3 benchmark treatment more scientifically explicit.
