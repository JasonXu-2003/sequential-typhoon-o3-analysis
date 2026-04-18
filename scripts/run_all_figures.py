from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


SCRIPT_GROUPS = {
    "preprocessing": [
        ("scripts/preprocessing/p03_regrid_era5_to_wrf.py", "--domain", "d01"),
        ("scripts/preprocessing/p03_regrid_era5_to_wrf.py", "--domain", "d02"),
    ],
    "main": [
        "scripts/main/m01_three_typhoon_tracks_d01.py",
        "scripts/main/m02_spatiotemporal_o3_psfc.py",
        "scripts/preprocessing/p06_calc_mda8_o3_grid.py",
        "scripts/main/m03_gba_lat_time_cross_section.py",
        "scripts/main/m04_o3_vertical_cross_section.py",
        "scripts/main/m05_pblh_city_timeseries.py",
        "scripts/main/m06_gba_ipr_analysis.py",
        "scripts/main/m07_wrf_layer_height_profile.py",
    ],
    "validation": [
        "scripts/validation/v01_unified_validation.py",
        ("scripts/validation/v02_grid_validation_era5.py", "--domain", "d01"),
        "scripts/validation/v02_grid_validation_era5.py",
        "scripts/validation/v03_station_validation_prd_o3.py",
    ],
    "supplement": [
        "scripts/supplement/s01_fnr_regime.py",
        "scripts/supplement/s02_domain_overview_gba.py",
        "scripts/supplement/s03_ibtracs_vs_wrf_tracks.py",
        "scripts/supplement/s04_domain_overview_with_stations.py",
        "scripts/supplement/s05_run_hysplit_back_trajectories.py",
        "scripts/supplement/s06_plot_hysplit_publication.py",
        "scripts/supplement/s07_vertical_cross_section_projected_wind.py",
        "scripts/supplement/s08_vertical_temperature_o3.py",
        "scripts/supplement/s09_temperature_inversion.py",
        "scripts/supplement/s10_subsidence_timeseries.py",
        "scripts/supplement/s11_adiabatic_heating_rate.py",
        "scripts/supplement/s12_vertical_velocity_2d.py",
    ],
}


def format_spec(spec: str | Sequence[str]) -> str:
    if isinstance(spec, str):
        return spec
    return " ".join(spec)


def run_script(spec: str | Sequence[str]) -> int:
    display = format_spec(spec)
    argv = [sys.executable, spec] if isinstance(spec, str) else [sys.executable, *spec]
    print(f"===== START {display} =====", flush=True)
    t0 = time.time()
    proc = subprocess.run(argv, cwd=PROJECT_ROOT)
    dt = time.time() - t0
    print(f"===== END {display} code={proc.returncode} elapsed={dt:.1f}s =====", flush=True)
    return proc.returncode


def main() -> int:
    print(f"Using Python: {sys.executable}", flush=True)
    for group_name, scripts in SCRIPT_GROUPS.items():
        print(f"\n########## {group_name.upper()} ##########", flush=True)
        for spec in scripts:
            code = run_script(spec)
            if code != 0:
                print(f"Stopped because {format_spec(spec)} failed.", flush=True)
                return code
    print("\nAll figure scripts completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
