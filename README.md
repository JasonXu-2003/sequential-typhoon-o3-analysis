# Sequential Typhoon Ozone Analysis

This repository is the public code release for a WRF-Chem case study on sequential tropical cyclones and ozone pollution over the Guangdong-Hong Kong-Macao Greater Bay Area. It is intended to accompany manuscript submission, peer review, and post-publication code sharing.

## Repository purpose

- Provide the analysis scripts used to preprocess inputs, evaluate model performance, and generate the manuscript figures.
- Keep the public repository focused on reusable code and lightweight documentation.
- Exclude local machine paths, large model outputs, observation archives, and manuscript working files from version control.

## Reproducibility scope

This public repository contains the code needed to reproduce the analysis workflow, assuming the required local datasets are available on the user's machine.

Included in Git:

- Preprocessing scripts for WRF-Chem, ERA5, and station-data preparation
- Validation scripts for WRF-vs-ERA5 and WRF-vs-observation evaluation
- Main-text and supplementary figure-generation scripts
- Public-safe configuration template and workflow documentation

Not included in Git:

- Raw WRF-Chem outputs
- ERA5 reanalysis files
- Observation archives and station lookup workbooks
- Generated figures, derived NetCDF files, and HYSPLIT work products
- Manuscript drafts, reference PDFs, and other writing assets

These items remain local and are intentionally ignored by Git.

## Workflow map

The script naming has been organized by workflow stage so the execution order is easy to follow:

- `scripts/preprocessing/p01` to `p06`
  Data extraction, station preprocessing, ERA5 regridding, and MDA8 preparation
- `scripts/validation/v01` to `v04`
  Model evaluation against ERA5 and station observations
- `scripts/main/m01` to `m07`
  Main manuscript figures following the narrative of the study
- `scripts/supplement/s01` to `s12`
  Supplementary diagnostics and supporting analyses

The main orchestration entry point is [`scripts/run_all_figures.py`](scripts/run_all_figures.py).

## Quick start

1. Create the environment:

   `conda env create -f environment.yml`

2. Activate it:

   `conda activate sequential-typhoon-o3`

3. Create a local path configuration:

   Copy `config/paths.example.json` to `config/paths.local.json`, then edit the paths for your machine.

4. Run the full workflow:

   `python scripts/run_all_figures.py`

5. Or run only a specific stage:

   `python scripts/validation/v01_unified_validation.py`

## Required local inputs

The scripts expect the following datasets or tools to exist locally:

- WRF-Chem outputs for domains `d01` and `d02`
- ERA5 meteorological fields used for gridded validation
- PRD/GBA surface observation data
- Station-matched WRF output tables for station validation
- Optional supplement inputs:
  city boundaries, IBTrACS track data, and a local HYSPLIT installation

## Data access

This repository is a code release, not a full data archive.

Publicly available datasets used by the workflow should be obtained directly from their original providers, including meteorological reanalysis, standard observational products, and public emissions inventories.

Some project-specific materials are not distributed through this repository:

- pre-processed model input files such as WPS intermediate files, emissions files, and boundary-condition files
- key processed model outputs used for figure generation
- validation tables prepared for the manuscript workflow

Because these materials are large and workstation-specific, they are not attached to the public code repository. Researchers who need them for verification or reuse should contact the corresponding author listed in the manuscript and request access.

## Validation note

The original validation workflow has been updated so that only the hourly station O3 summary method changes:

- Hourly O3 `NMB` and `NME` use an `80 ug m-3` observation cutoff, following the intended Emery-style benchmark treatment
- Hourly O3 `R` still uses all valid hourly observation-model pairs
- Rolling 8 h, MDA8, and meteorological/grid validation logic remain unchanged

This lets the public code reflect the revised validation treatment without rewriting the rest of the legacy evaluation workflow.

## Repository layout

- [`scripts/`](scripts/)
  Public analysis code grouped by workflow stage
- [`config/`](config/)
  Public path template and configuration notes

Local-only directories such as `data/`, `results/`, and manuscript support notes are intentionally ignored so that the public repository stays code-only.

## Public release notes

- License: [`MIT`](LICENSE)
- This repository is structured for public release alongside a manuscript submission.
- If the paper title, DOI, or citation details change during review or after acceptance, update this README and optionally add a `CITATION.cff` file.
- The data-availability wording in the manuscript should stay consistent with this repository description: public standard datasets should be cited by source, while project-specific processed inputs and outputs should be requested from the corresponding author.

## Suggested citation placeholder

If you are releasing this repository before final publication, a simple placeholder is enough:

`Code repository for the sequential typhoon ozone study manuscript, public release version.`

After acceptance, this section should be updated with the final article citation and DOI.
