#!/usr/bin/env python3
"""
Run Nsight Compute on MatXtract hot/cold NVTX ranges and save:
- .ncu-rep report files
- raw CSV console output
- a summary CSV of all runs

Edit the paths below before running.
"""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


# ----------------------------
# EDIT THESE PATHS
# ----------------------------
PROJECT_ROOT = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract")
EXE = PROJECT_ROOT / "build-4050" / "Release" / "matxtract.exe"
MATRIX_DIR = PROJECT_ROOT / "data" / "matrices"
OUT_DIR = PROJECT_ROOT / "results" / "ncu_4050"

# Optional override: full path to ncu.exe (set if auto-detect fails)
NCU_PATH_OVERRIDE = os.environ.get("NCU_PATH", "").strip()


def resolve_ncu() -> Path:
    """Find ncu.exe. subprocess needs a real .exe; PATH may only expose ncu.bat."""
    if NCU_PATH_OVERRIDE:
        p = Path(NCU_PATH_OVERRIDE)
        if p.is_file():
            return p
        raise FileNotFoundError(f"NCU_PATH does not exist: {p}")

    w = shutil.which("ncu")
    if w:
        p = Path(w)
        if p.suffix.lower() == ".bat":
            exe = p.parent / "target" / "windows-desktop-win7-x64" / "ncu.exe"
            if exe.is_file():
                return exe
        if p.suffix.lower() == ".exe" and p.is_file():
            return p

    nvidia = Path(r"C:\Program Files\NVIDIA Corporation")
    if nvidia.is_dir():
        for root in sorted(nvidia.glob("Nsight Compute *"), reverse=True):
            exe = root / "target" / "windows-desktop-win7-x64" / "ncu.exe"
            if exe.is_file():
                return exe

    raise FileNotFoundError(
        "Could not find ncu.exe. Install Nsight Compute, or set NCU_PATH to the full path "
        "to ncu.exe (e.g. ...\\Nsight Compute 2026.1.1\\target\\windows-desktop-win7-x64\\ncu.exe)."
    )

# Modes to profile. Remove one if you only want a single benchmark mode.
MODES = ["cruxBO", "cruxML"]

# NVTX range labels must match the strings used in your code.
REGIONS: Dict[str, str] = {
    "hot": "Hot Tensor Core Kernels",
    "cold": "Cold CUDA-core Kernels",
}

# The 10 curated matrices
MATRICES = [
    "ash85.mtx",
    "west0479.mtx",
    "arc130.mtx",
    "bcsstk14.mtx",
    "poisson3Da.mtx",
    "s3rmt3m3.mtx",
    "consph.mtx",
    "rajat31.mtx",
    "cop20k_A.mtx",
    "cant.mtx",
]

# Nsight Compute collection settings
# `full` is the broad default if you want a comprehensive baseline first.
PROFILE_SET = "full"

# CSV output from ncu is redirected to files; this script also stores a summary CSV.
SUMMARY_CSV = OUT_DIR / "ncu_summary.csv"


def run_cmd(cmd: List[str], stdout_path: Path, stderr_path: Path) -> int:
    """Run a command and save stdout/stderr to files."""
    proc = subprocess.run(cmd, text=True, capture_output=True)
    stdout_path.write_text(proc.stdout, encoding="utf-8", errors="replace")
    stderr_path.write_text(proc.stderr, encoding="utf-8", errors="replace")
    return proc.returncode


def main() -> None:
    if not EXE.exists():
        raise FileNotFoundError(f"Executable not found: {EXE}")

    ncu_exe = resolve_ncu()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    matrix_lookup = {p.name: p for p in MATRIX_DIR.rglob("*.mtx")}
    rows = []

    for matrix_name in MATRICES:
        matrix_path = matrix_lookup.get(matrix_name)
        if matrix_path is None:
            print(f"[SKIP] Missing matrix: {matrix_name}")
            rows.append({
                "matrix": matrix_name,
                "mode": "",
                "region": "",
                "status": "missing_matrix",
                "returncode": "",
                "report_file": "",
                "csv_file": "",
                "stderr_file": "",
            })
            continue

        for mode in MODES:
            for region_key, nvtx_label in REGIONS.items():
                run_name = f"{matrix_path.stem}_{mode}_{region_key}"
                report_base = OUT_DIR / run_name
                report_file = str(report_base) + ".ncu-rep"
                csv_file = OUT_DIR / f"{run_name}.csv"
                stderr_file = OUT_DIR / f"{run_name}.stderr.txt"

                cmd = [
                    str(ncu_exe),
                    "--set", PROFILE_SET,
                    "--nvtx",
                    "--nvtx-include", nvtx_label,
                    "--csv",
                    "--page", "raw",
                    "--force-overwrite=true",
                    "-o", str(report_base),
                    str(EXE),
                    "--mode", mode,
                    "--input", str(matrix_path),
                ]

                print(f"[RUN] matrix={matrix_name} mode={mode} region={region_key}")
                rc = run_cmd(cmd, csv_file, stderr_file)

                rows.append({
                    "matrix": matrix_name,
                    "mode": mode,
                    "region": region_key,
                    "status": "ok" if rc == 0 else "failed",
                    "returncode": rc,
                    "report_file": report_file,
                    "csv_file": str(csv_file),
                    "stderr_file": str(stderr_file),
                })

                print(f"      rc={rc} -> {report_file}")

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "matrix",
                "mode",
                "region",
                "status",
                "returncode",
                "report_file",
                "csv_file",
                "stderr_file",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved summary CSV: {SUMMARY_CSV}")


if __name__ == "__main__":
    main()