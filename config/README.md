# Local Path Configuration

This repository keeps machine-specific paths out of tracked code.

## How to configure

1. Copy `config/paths.example.json` to `config/paths.local.json`.
2. Replace each placeholder with the correct absolute path on your machine.
3. Run scripts normally. `project_config.py` loads `config/paths.local.json` by default.

You can also point to another config file by setting the environment variable `SEQUENTIAL_TYPOON_O3_CONFIG`.

## Notes

- `paths.local.json` is ignored by Git and should not be committed.
- Core scripts require WRF output, ERA5 input, station observations, and station-matched WRF files.
- Some supplement scripts additionally require a city shapefile, IBTrACS shapefile, and a local HYSPLIT installation.
