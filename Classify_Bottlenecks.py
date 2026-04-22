#!/usr/bin/env python3
"""
Classify MatXtract/Nsight results into bottleneck categories.

Input:
- A CSV with one row per run.
- Works best with a merged CSV that includes Nsight Compute metrics.

Expected columns (use what you have; missing columns are allowed):
- matrix
- mode
- runtime_ms
- cpu_gpu_gap_ms
- launch_latency_ms
- occupancy_pct
- sm_efficiency_pct
- tensor_util_pct
- l1_hit_rate_pct
- l2_hit_rate_pct
- dram_throughput_pct_peak
- reg_bank_stall_pct
- register_pressure_pct
- shared_mem_stall_pct
- mem_stall_pct

Output:
- A new CSV with:
  category
  confidence
  reason

This is a heuristic classifier, not a ground-truth profiler.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional


# Project root (directory containing this script)
PROJECT_ROOT = Path(__file__).resolve().parent

# Default output; input is resolved in main() unless overridden
OUTPUT_CSV = PROJECT_ROOT / "results" / "ncu_classified_results.csv"


def _first_existing_file(paths: list[Path]) -> Path | None:
    for candidate in paths:
        p = candidate.expanduser()
        if p.is_file():
            return p.resolve()
        alt = (PROJECT_ROOT / p).resolve()
        if alt.is_file():
            return alt
    return None


def resolve_input_csv(explicit: Path | None) -> Path:
    """
    Pick an input CSV: explicit --input, INPUT_CSV env, then defaults.
    Prefer ncu_merged_results.csv when present; otherwise benchmark_results.csv.

    If --input or INPUT_CSV points to a missing file (e.g. leftover env from docs),
    we warn and fall back to defaults instead of failing.
    """
    defaults = [
        PROJECT_ROOT / "results" / "ncu_merged_results.csv",
        PROJECT_ROOT / "results" / "benchmark_results.csv",
    ]

    if explicit is not None:
        found = _first_existing_file([explicit])
        if found is not None:
            return found
        print(f"[WARN] --input not found ({explicit}); using first available default.")
    else:
        env = os.environ.get("INPUT_CSV", "").strip()
        if env:
            found = _first_existing_file([Path(env)])
            if found is not None:
                return found
            print(f"[WARN] INPUT_CSV set but file not found ({env!r}); ignoring env.")

    for p in defaults:
        if p.is_file():
            return p

    raise FileNotFoundError(
        "No input CSV found. Create one of:\n"
        f"  - {defaults[0]}  (merged Nsight Compute metrics)\n"
        f"  - {defaults[1]}  (from run_benchmark.py)\n"
        "Or pass --input path/to.csv (absolute or under project root)."
    )


def to_float(value: object) -> Optional[float]:
    """Convert strings like '87.2', '87.2%', or empty values to float."""
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() in {"nan", "none", "null", "-"}:
        return None
    if s.endswith("%"):
        s = s[:-1].strip()
    try:
        return float(s)
    except ValueError:
        return None


def get(row: Dict[str, str], *names: str) -> Optional[float]:
    """Return the first matching column as float."""
    for name in names:
        if name in row:
            v = to_float(row.get(name))
            if v is not None:
                return v
    return None


def add_score(scores: Dict[str, float], key: str, amount: float) -> None:
    scores[key] = scores.get(key, 0.0) + amount


def classify_row(row: Dict[str, str]) -> Tuple[str, float, str]:
    """
    Return (category, confidence, reason).
    Confidence is a rough 0..1 heuristic.
    """
    scores: Dict[str, float] = {
        "compute-bound": 0.0,
        "memory-bound": 0.0,
        "launch-overhead-bound": 0.0,
        "occupancy-limited": 0.0,
        "register-pressure-limited": 0.0,
    }

    runtime_ms = get(row, "runtime_ms", "runtime")
    cpu_gpu_gap_ms = get(row, "cpu_gpu_gap_ms", "host_gpu_gap_ms", "gap_ms")
    launch_latency_ms = get(row, "launch_latency_ms", "kernel_launch_latency_ms")
    occupancy = get(row, "occupancy_pct", "occupancy")
    sm_eff = get(row, "sm_efficiency_pct", "sm_efficiency")
    tensor_util = get(row, "tensor_util_pct", "tensor_core_util_pct", "tensor_utilization_pct")
    l1_hit = get(row, "l1_hit_rate_pct", "l1_tex_hit_rate_pct")
    l2_hit = get(row, "l2_hit_rate_pct")
    dram_peak = get(row, "dram_throughput_pct_peak", "dram_util_pct", "dram_bw_pct_peak")
    reg_bank = get(row, "reg_bank_stall_pct", "register_bank_stall_pct", "bank_conflict_pct")
    reg_pressure = get(row, "register_pressure_pct", "reg_pressure_pct")
    shared_mem = get(row, "shared_mem_stall_pct", "shared_memory_stall_pct")
    mem_stall = get(row, "mem_stall_pct", "memory_stall_pct")

    # Normalize missing metrics into a neutral baseline.
    # These are intentionally simple heuristics.
    if cpu_gpu_gap_ms is not None and runtime_ms:
        if cpu_gpu_gap_ms / max(runtime_ms, 1e-6) > 0.15:
            add_score(scores, "launch-overhead-bound", 3.0)
        elif cpu_gpu_gap_ms / max(runtime_ms, 1e-6) > 0.05:
            add_score(scores, "launch-overhead-bound", 1.5)

    if launch_latency_ms is not None:
        if launch_latency_ms > 5.0:
            add_score(scores, "launch-overhead-bound", 2.0)
        elif launch_latency_ms > 1.0:
            add_score(scores, "launch-overhead-bound", 1.0)

    if occupancy is not None:
        if occupancy < 40.0:
            add_score(scores, "occupancy-limited", 3.0)
        elif occupancy < 60.0:
            add_score(scores, "occupancy-limited", 1.5)

    if reg_bank is not None:
        if reg_bank > 20.0:
            add_score(scores, "register-pressure-limited", 3.0)
        elif reg_bank > 10.0:
            add_score(scores, "register-pressure-limited", 1.5)

    if reg_pressure is not None:
        if reg_pressure > 70.0:
            add_score(scores, "register-pressure-limited", 2.0)
        elif reg_pressure > 50.0:
            add_score(scores, "register-pressure-limited", 1.0)

    if shared_mem is not None:
        if shared_mem > 20.0:
            add_score(scores, "register-pressure-limited", 1.5)

    if l1_hit is not None:
        if l1_hit < 60.0:
            add_score(scores, "memory-bound", 1.5)
    if l2_hit is not None:
        if l2_hit < 70.0:
            add_score(scores, "memory-bound", 1.0)

    if mem_stall is not None:
        if mem_stall > 25.0:
            add_score(scores, "memory-bound", 2.0)
        elif mem_stall > 15.0:
            add_score(scores, "memory-bound", 1.0)

    if dram_peak is not None:
        if dram_peak > 75.0:
            add_score(scores, "memory-bound", 2.5)
        elif dram_peak > 50.0:
            add_score(scores, "memory-bound", 1.5)

    if tensor_util is not None:
        if tensor_util > 70.0:
            add_score(scores, "compute-bound", 2.5)
        elif tensor_util > 50.0:
            add_score(scores, "compute-bound", 1.5)

    if sm_eff is not None:
        if sm_eff > 75.0:
            add_score(scores, "compute-bound", 2.0)
        elif sm_eff > 55.0:
            add_score(scores, "compute-bound", 1.0)

    # Balance rules: if memory indicators are strong, they can dominate.
    if tensor_util is not None and dram_peak is not None:
        if tensor_util > 70.0 and dram_peak < 50.0:
            add_score(scores, "compute-bound", 1.5)
        if dram_peak > 75.0 and tensor_util < 55.0:
            add_score(scores, "memory-bound", 1.5)

    # Pick the highest score.
    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_category, best_score = ordered[0]
    second_score = ordered[1][1] if len(ordered) > 1 else 0.0

    # Confidence from score margin.
    if best_score <= 0.0:
        category = "unclear"
        confidence = 0.20
    else:
        margin = best_score - second_score
        confidence = min(0.95, 0.35 + 0.12 * best_score + 0.08 * margin)
        category = best_category

    reasons: List[str] = []
    if category == "launch-overhead-bound":
        if cpu_gpu_gap_ms is not None:
            reasons.append(f"cpu_gpu_gap_ms={cpu_gpu_gap_ms:g}")
        if launch_latency_ms is not None:
            reasons.append(f"launch_latency_ms={launch_latency_ms:g}")
    elif category == "occupancy-limited":
        if occupancy is not None:
            reasons.append(f"occupancy_pct={occupancy:g}")
    elif category == "register-pressure-limited":
        if reg_bank is not None:
            reasons.append(f"reg_bank_stall_pct={reg_bank:g}")
        if reg_pressure is not None:
            reasons.append(f"register_pressure_pct={reg_pressure:g}")
        if shared_mem is not None:
            reasons.append(f"shared_mem_stall_pct={shared_mem:g}")
    elif category == "memory-bound":
        if l1_hit is not None:
            reasons.append(f"l1_hit_rate_pct={l1_hit:g}")
        if l2_hit is not None:
            reasons.append(f"l2_hit_rate_pct={l2_hit:g}")
        if dram_peak is not None:
            reasons.append(f"dram_throughput_pct_peak={dram_peak:g}")
        if mem_stall is not None:
            reasons.append(f"mem_stall_pct={mem_stall:g}")
    elif category == "compute-bound":
        if tensor_util is not None:
            reasons.append(f"tensor_util_pct={tensor_util:g}")
        if sm_eff is not None:
            reasons.append(f"sm_efficiency_pct={sm_eff:g}")

    reason = "; ".join(reasons) if reasons else "heuristic classification from available metrics"
    return category, round(confidence, 3), reason


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify bottleneck heuristics from a metrics CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input CSV (default: results/ncu_merged_results.csv or results/benchmark_results.csv)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output CSV (default: {OUTPUT_CSV})",
    )
    args = parser.parse_args()

    input_csv = resolve_input_csv(args.input)
    output_csv = (args.output.expanduser().resolve() if args.output else OUTPUT_CSV)

    print(f"Using input:  {input_csv}")
    print(f"Using output: {output_csv}")

    with input_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise ValueError("Input CSV is empty.")

    fieldnames = list(rows[0].keys())
    extra_fields = ["category", "confidence", "reason"]

    out_fields = fieldnames[:]
    for ef in extra_fields:
        if ef not in out_fields:
            out_fields.append(ef)

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()

        for row in rows:
            category, confidence, reason = classify_row(row)
            row["category"] = category
            row["confidence"] = confidence
            row["reason"] = reason
            writer.writerow(row)

    print(f"Saved classified results to: {output_csv}")


if __name__ == "__main__":
    main()