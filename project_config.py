from __future__ import annotations

import json
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_ROOT = PROJECT_ROOT / "config"
DEFAULT_LOCAL_CONFIG = CONFIG_ROOT / "paths.local.json"
EXAMPLE_CONFIG = CONFIG_ROOT / "paths.example.json"
CONFIG_ENV_VAR = "SEQUENTIAL_TYPOON_O3_CONFIG"

SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
DOCS_ROOT = PROJECT_ROOT / "docs"
RESULTS_ROOT = PROJECT_ROOT / "results"
RESULTS_REFERENCE_ROOT = PROJECT_ROOT / "results_reference"
DATA_ROOT = PROJECT_ROOT / "data"
DATA_PROCESSED_ROOT = DATA_ROOT / "processed"
DATA_DERIVED_ROOT = DATA_ROOT / "derived"


def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def first_existing(*candidates: Path | str | None) -> Path:
    valid_candidates = [Path(candidate) for candidate in candidates if candidate is not None]
    if not valid_candidates:
        raise ValueError("first_existing requires at least one non-empty candidate path.")
    for candidate in valid_candidates:
        if candidate.exists():
            return candidate
    return valid_candidates[0]


def _resolve_config_path(raw_value: str | None, config_path: Path) -> Path | None:
    if raw_value in (None, ""):
        return None
    path = Path(raw_value).expanduser()
    if not path.is_absolute():
        path = (config_path.parent / path).resolve()
    return path


def _load_external_path_config() -> tuple[Path, dict[str, Path | None]]:
    candidate_paths: list[Path] = []

    env_value = os.environ.get(CONFIG_ENV_VAR)
    if env_value:
        candidate_paths.append(Path(env_value).expanduser())
    candidate_paths.append(DEFAULT_LOCAL_CONFIG)

    for candidate in candidate_paths:
        if candidate.exists():
            raw_data = json.loads(candidate.read_text(encoding="utf-8"))
            resolved = {
                key: _resolve_config_path(value, candidate)
                for key, value in raw_data.items()
            }
            return candidate, resolved

    rel_example = EXAMPLE_CONFIG.relative_to(PROJECT_ROOT)
    rel_local = DEFAULT_LOCAL_CONFIG.relative_to(PROJECT_ROOT)
    raise FileNotFoundError(
        "Machine-specific path config not found. "
        f"Copy {rel_example} to {rel_local}, fill in local paths, "
        f"or set {CONFIG_ENV_VAR} to a custom JSON config file."
    )


def _config_path(name: str, *, required: bool = True) -> Path | None:
    value = EXTERNAL_PATHS.get(name)
    if value is None and required:
        raise KeyError(
            f"Missing required config key '{name}' in {ACTIVE_CONFIG_PATH}. "
            f"See {EXAMPLE_CONFIG} for the expected schema."
        )
    return value


ACTIVE_CONFIG_PATH, EXTERNAL_PATHS = _load_external_path_config()

RESULTS_MAIN_ROOT = ensure_dir(RESULTS_ROOT / "main")
RESULTS_VALIDATION_ROOT = ensure_dir(RESULTS_ROOT / "validation")
RESULTS_SUPPLEMENT_ROOT = ensure_dir(RESULTS_ROOT / "supplement")
RESULTS_FIGURES_ROOT = ensure_dir(RESULTS_ROOT / "figures")
ensure_dir(DATA_ROOT)
ensure_dir(DATA_PROCESSED_ROOT)
ensure_dir(DATA_DERIVED_ROOT)

WRF_D01_FILE = _config_path("wrf_d01_file")
WRF_D02_FILE = _config_path("wrf_d02_file")
WRF_D02_DIAG_FILE = first_existing(
    _config_path("wrf_d02_diag_file", required=False),
    WRF_D02_FILE,
)
WRF_RAW_INPUT_DIR = first_existing(
    _config_path("wrf_raw_input_dir", required=False),
    WRF_D01_FILE.parent if WRF_D01_FILE is not None else None,
    WRF_D02_FILE.parent if WRF_D02_FILE is not None else None,
)

WRF_EXTRACTED_DIR = ensure_dir(DATA_ROOT / "wrfout_dir")

ERA5_RAW_INSTANT = _config_path("era5_raw_instant")
ERA5_RAW_ACCUM = _config_path("era5_raw_accum")
ERA5_ON_WRF_D01 = first_existing(
    DATA_PROCESSED_ROOT / "ERA5_on_WRFgrid_d01_20250917_18_to_20250927_18.nc",
    _config_path("era5_on_wrf_d01", required=False),
)
ERA5_ON_WRF_D02 = first_existing(
    DATA_PROCESSED_ROOT / "ERA5_on_WRFgrid_d02_20250917_18_to_20250927_18.nc",
    _config_path("era5_on_wrf_d02", required=False),
)

OBS_PRD_UTC_DIR = _config_path("obs_prd_utc_dir")
OBS_PRD_LOCAL_DIR = first_existing(
    _config_path("obs_prd_local_dir", required=False),
    DATA_DERIVED_ROOT / "PRD_per_station_20250101-20251206",
)
OBS_CHINA_INPUT_DIR = first_existing(
    _config_path("obs_china_input_dir", required=False),
    DATA_DERIVED_ROOT / "china_sites_20250101-20251206",
)
WRF_STATION_PRD_DIR = _config_path("wrf_station_prd_dir")

CITY_SHP = _config_path("city_shp", required=False)
STATION_LIST_XLSX = _config_path("station_list_xlsx", required=False)
IBTRACS_SHP = _config_path("ibtracs_shp", required=False)
HYSPLIT_EXEC_ROOT = _config_path("hysplit_exec_root", required=False)
HYSPLIT_WORKING_ROOT = _config_path("hysplit_working_root", required=False)
HYSPLIT_ARLMAP = _config_path("hysplit_arlmap", required=False)


PATHS = {
    "project_root": PROJECT_ROOT,
    "scripts_root": SCRIPTS_ROOT,
    "docs_root": DOCS_ROOT,
    "config_root": CONFIG_ROOT,
    "active_config_path": ACTIVE_CONFIG_PATH,
    "config_example_path": EXAMPLE_CONFIG,
    "results_root": RESULTS_ROOT,
    "results_main_root": RESULTS_MAIN_ROOT,
    "results_validation_root": RESULTS_VALIDATION_ROOT,
    "results_supplement_root": RESULTS_SUPPLEMENT_ROOT,
    "results_figures_root": RESULTS_FIGURES_ROOT,
    "results_reference_root": RESULTS_REFERENCE_ROOT,
    "data_root": DATA_ROOT,
    "data_processed_root": DATA_PROCESSED_ROOT,
    "data_derived_root": DATA_DERIVED_ROOT,
    "wrf_d01_file": WRF_D01_FILE,
    "wrf_d02_file": WRF_D02_FILE,
    "wrf_d02_diag_file": WRF_D02_DIAG_FILE,
    "wrf_raw_input_dir": WRF_RAW_INPUT_DIR,
    "wrf_extracted_dir": WRF_EXTRACTED_DIR,
    "era5_raw_instant": ERA5_RAW_INSTANT,
    "era5_raw_accum": ERA5_RAW_ACCUM,
    "era5_on_wrf_d01": ERA5_ON_WRF_D01,
    "era5_on_wrf_d02": ERA5_ON_WRF_D02,
    "obs_prd_utc_dir": OBS_PRD_UTC_DIR,
    "obs_prd_local_dir": OBS_PRD_LOCAL_DIR,
    "obs_china_input_dir": OBS_CHINA_INPUT_DIR,
    "wrf_station_prd_dir": WRF_STATION_PRD_DIR,
    "city_shp": CITY_SHP,
    "station_list_xlsx": STATION_LIST_XLSX,
    "ibtracs_shp": IBTRACS_SHP,
    "hysplit_exec_root": HYSPLIT_EXEC_ROOT,
    "hysplit_working_root": HYSPLIT_WORKING_ROOT,
    "hysplit_arlmap": HYSPLIT_ARLMAP,
}
