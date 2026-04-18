#!/usr/bin/env python3
"""Run publication-oriented HYSPLIT backward trajectories for key GBA episodes.

This script creates isolated HYSPLIT working directories, writes CONTROL/TRAJ.CFG,
runs hyts_std and trajplot, and exports PS/PDF/PNG outputs for later assembly.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from project_config import PATHS, ensure_dir

HYSPLIT_EXEC = PATHS["hysplit_exec_root"]
HYSPLIT_WORKING = PATHS["hysplit_working_root"]
ARLMAP = PATHS["hysplit_arlmap"]
WORK_BASE = ensure_dir(PATHS["data_derived_root"] / "hysplit_work")
OUTPUT_BASE = ensure_dir(PATHS["results_supplement_root"] / "hysplit_back_trajectories")
WRF_D01_FILE = Path(PATHS["wrf_d01_file"])

# Legacy HYSPLIT utilities do not handle whitespace in file paths robustly.
STAGING_WORK_BASE = Path("/tmp/sequential_typhoon_o3_hysplit_work")
STAGING_OUTPUT_BASE = Path("/tmp/sequential_typhoon_o3_hysplit_output")
STAGING_METEO_BASE = Path("/tmp/sequential_typhoon_o3_hysplit_meteo")

ARW2ARL_EXEC = HYSPLIT_EXEC / "arw2arl"
ARLDATA_CFG = HYSPLIT_WORKING / "ARLDATA.CFG"
WRFDATA_CFG = HYSPLIT_WORKING / "WRFDATA.CFG"
METEO_FILE = "ARW_project_wrf_d01"

PS2PDF = shutil.which("ps2pdf") or "/opt/homebrew/bin/ps2pdf"
GS = shutil.which("gs") or "/opt/homebrew/bin/gs"

CONFIG_FILES = ("ASCDATA.CFG", "ARLDATA.CFG", "WRFDATA.CFG")

RECEPTORS = [
    ("Guangzhou", 23.13, 113.26),
    ("Shenzhen", 22.55, 114.07),
    ("Hong_Kong", 22.32, 114.17),
]
HEIGHTS_M = (100.0, 500.0, 1000.0)

# Keep the times close to the user's already-tested trajectory snapshots.
CASES = [
    ("20250922_07UTC", 25, 9, 22, 7),
    ("20250924_07UTC", 25, 9, 24, 7),
    ("20250925_07UTC", 25, 9, 25, 7),
    ("20250926_08UTC", 25, 9, 26, 8),
]

RUNTIME_HOURS = -48
VERTICAL_MOTION = 0
TOP_OF_MODEL_M = 10000.0


def ensure_workdir(case_dir: Path) -> None:
    if HYSPLIT_WORKING is None or not HYSPLIT_WORKING.exists():
        raise FileNotFoundError(
            "HYSPLIT working directory not found. "
            "Set 'hysplit_working_root' in config/paths.local.json."
        )
    case_dir.mkdir(parents=True, exist_ok=True)
    for cfg in CONFIG_FILES:
        shutil.copy2(HYSPLIT_WORKING / cfg, case_dir / cfg)


def prepare_hysplit_meteo() -> Path:
    if HYSPLIT_EXEC is None or not HYSPLIT_EXEC.exists():
        raise FileNotFoundError(
            "HYSPLIT exec directory not found. "
            "Set 'hysplit_exec_root' in config/paths.local.json."
        )
    STAGING_METEO_BASE.mkdir(parents=True, exist_ok=True)
    meteo_path = STAGING_METEO_BASE / METEO_FILE
    if meteo_path.exists():
        meteo_path.unlink()
    cmd = [
        str(ARW2ARL_EXEC),
        f"-i{WRF_D01_FILE}",
        f"-o{meteo_path}",
        f"-p{ARLDATA_CFG}",
        f"-v{WRFDATA_CFG}",
    ]
    print(f"Generating HYSPLIT meteo from {WRF_D01_FILE}")
    subprocess.run(cmd, cwd=STAGING_METEO_BASE, check=True)
    return meteo_path


def write_control(case_dir: Path, tdump_path: Path, meteo_path: Path, yy: int, mm: int, dd: int, hh: int) -> None:
    lines: list[str] = [f"{yy:02d} {mm:02d} {dd:02d} {hh:02d}", str(len(RECEPTORS) * len(HEIGHTS_M))]
    for _, lat, lon in RECEPTORS:
        for height in HEIGHTS_M:
            lines.append(f"{lat:.2f} {lon:.2f} {height:.1f}")
    lines.extend(
        [
            str(RUNTIME_HOURS),
            str(VERTICAL_MOTION),
            f"{TOP_OF_MODEL_M:.1f}",
            "1",
            f"{meteo_path.parent}/",
            meteo_path.name,
            f"{tdump_path.parent}/",
            tdump_path.name,
        ]
    )
    (case_dir / "CONTROL").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_traj_cfg(case_dir: Path) -> None:
    text = """ &SETUP
 tratio = 0.75,
 delt = 0.0,
 mgmin = 10,
 khmax = 9999,
 kmixd = 0,
 kmsl = 0,
 kagl = 1,
 k10m = 1,
 nstr = 0,
 mhrs = 9999,
 nver = 0,
 tout = 60,
 tm_pres = 1,
 tm_tpot = 0,
 tm_tamb = 0,
 tm_rain = 0,
 tm_mixd = 0,
 tm_relh = 0,
 tm_sphu = 0,
 tm_mixr = 0,
 tm_dswf = 0,
 tm_terr = 0,
 tm_uwnd = 0,
 tm_vwnd = 0,
 dxf = 1.00,
 dyf = 1.00,
 dzf = 0.01,
 messg = 'MESSAGE',
 /
"""
    (case_dir / "TRAJ.CFG").write_text(text, encoding="utf-8")


def run_command(cmd: list[str], cwd: Path, log_path: Path | None = None) -> None:
    if log_path is None:
        subprocess.run(cmd, cwd=cwd, check=True)
    else:
        with log_path.open("w", encoding="utf-8") as log:
            subprocess.run(cmd, cwd=cwd, check=True, stdout=log, stderr=subprocess.STDOUT)


def convert_ps(ps_path: Path) -> tuple[Path, Path]:
    pdf_path = ps_path.with_suffix(".pdf")
    png_path = ps_path.with_suffix(".png")
    subprocess.run([PS2PDF, str(ps_path), str(pdf_path)], check=True)
    subprocess.run(
        [
            GS,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-sDEVICE=pngalpha",
            "-r220",
            f"-sOutputFile={png_path}",
            str(pdf_path),
        ],
        check=True,
    )
    return pdf_path, png_path


def main() -> None:
    if ARLMAP is None or not ARLMAP.exists():
        raise FileNotFoundError(
            "HYSPLIT arlmap file not found. Set 'hysplit_arlmap' in config/paths.local.json."
        )
    STAGING_WORK_BASE.mkdir(parents=True, exist_ok=True)
    STAGING_OUTPUT_BASE.mkdir(parents=True, exist_ok=True)
    meteo_path = prepare_hysplit_meteo()

    for case_name, yy, mm, dd, hh in CASES:
        case_dir = STAGING_WORK_BASE / case_name
        ensure_workdir(case_dir)

        stem = f"HYSPLIT_BackwardTraj_d01_{case_name}_GZ_SZ_HK"
        tdump_path = STAGING_OUTPUT_BASE / f"{stem}.tdump"
        ps_path = STAGING_OUTPUT_BASE / f"{stem}.ps"
        log_path = STAGING_OUTPUT_BASE / f"{stem}.log"

        write_control(case_dir, tdump_path, meteo_path, yy, mm, dd, hh)
        write_traj_cfg(case_dir)

        run_command([str(HYSPLIT_EXEC / "hyts_std")], cwd=case_dir, log_path=log_path)
        run_command(
            [
                str(HYSPLIT_EXEC / "trajplot"),
                f"-i{tdump_path}",
                f"-j{ARLMAP}",
                f"-o{ps_path}",
            ],
            cwd=case_dir,
        )
        pdf_path, png_path = convert_ps(ps_path)

        work_target = WORK_BASE / case_name
        if work_target.exists():
            shutil.rmtree(work_target)
        shutil.copytree(case_dir, work_target)

        # Copy staged outputs back into the project results tree.
        for src in (tdump_path, ps_path, pdf_path, png_path, log_path):
            shutil.copy2(src, OUTPUT_BASE / src.name)

    print(f"Finished HYSPLIT outputs under: {OUTPUT_BASE}")


if __name__ == "__main__":
    main()
