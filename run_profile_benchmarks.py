#!/usr/bin/env python3
from __future__ import annotations

import csv
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract")
PROFILE_DIR = PROJECT_ROOT / "generated_profiles"
OUT_CSV = PROJECT_ROOT / "results" / "profile_benchmark_results.csv"

# Change if your executable name differs
EXE_NAME = "matxtract.exe"

# Example matrix input
MATRIX = PROJECT_ROOT / "data" / "matrices" / "ash85.mtx"

PROFILES = [
    "baseline_sm89",
    "fused_kernels",
    "register_limited_64",
    "sharedmem_relayout",
    "tc_block_optimized",
    "blackwell_fp8",
    "blackwell_fp4",
    "blackwell_fused_fp8_tuned",
]

def run(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr

def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for profile in PROFILES:
        build_dir = PROFILE_DIR / ".." / "build-profiles" / profile
        exe = build_dir / EXE_NAME

        if not exe.exists():
            rows.append({
                "profile": profile,
                "status": "missing_executable",
                "returncode": "",
                "runtime_note": "",
            })
            print(f"[SKIP] {profile}: missing executable")
            continue

        cmd = [str(exe), "--mode", "cruxBO", "--input", str(MATRIX)]
        print(f"[RUN] {profile}")
        rc, out, err = run(cmd)

        rows.append({
            "profile": profile,
            "status": "ok" if rc == 0 else "failed",
            "returncode": rc,
            "runtime_note": (out[:200] + " | " + err[:200]).strip(),
        })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["profile", "status", "returncode", "runtime_note"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {OUT_CSV}")

if __name__ == "__main__":
    main()