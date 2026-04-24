# MatXtract — Benchmarking & Profiling on the NVIDIA RTX 4050 Laptop GPU

> **Course:** Indiana University — High Performance Computing (E517)  
> **Author:** Nithish Sriram Srinivasan  
> **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (Ada Lovelace, SM89)

---

## Overview

This repository contains the full benchmarking and profiling pipeline for **MatXtract** — a CUDA-based sparse matrix extraction and transformation library — evaluated on an NVIDIA RTX 4050 Laptop GPU.

Ten real-world sparse matrices from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu) were benchmarked across three execution modes:

| Mode | Description |
|---|---|
| `cruxBO` | Custom blocked-output kernel strategy |
| `cruxML` | Machine-learning-guided mode selection |
| `cuSPARSE` | NVIDIA vendor-optimized sparse BLAS (reference) |

A **baseline** build was compared against an **sm_89-optimized** build compiled with fast-math flags and line-info instrumentation. Nsight Systems traces were collected for all 20 scripted runs.

---

## Hardware & Software

| Parameter | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| Architecture | Ada Lovelace (SM89) |
| CUDA Cores | 2048 |
| VRAM | 6 GB GDDR6 |
| Memory Bandwidth | 96 GB/s |
| CPU | Intel Core i7-13700H |
| RAM | 16 GB DDR5 |
| OS | Windows 11 |
| CUDA Toolkit | 12.x |
| Build System | CMake 3.24+ / Ninja |
| Host Compiler | MSVC Visual Studio 2022 (`/O2`) |
| Profiling Tools | Nsight Systems 2024.x, Nsight Compute 2024.x |
| Python | 3.11 (automation scripts) |

---

## Repository Structure

```
BenchMark-Testing-of-4050/
├── data/
│   └── matrices/              # SuiteSparse .mtx files (downloaded by script)
├── build-baseline/            # Unprofiled reference build (sm_89, no fast-math)
├── build-4050/                # Optimized build (sm_89, --use_fast_math, -O3, /O2)
├── build-4050-ninja/          # Ninja generator variant (VS Code task integration)
├── results/
│   ├── benchmark_results.csv  # 90-row benchmark output
│   ├── comparison.csv         # Baseline vs. optimized speedup
│   ├── nsys_4050/             # Nsight Systems .nsys-rep trace files (20 total)
│   ├── generated_profiles/    # Per-matrix JSON optimization profiles
│   └── figures/               # Matplotlib output plots
├── scripts/
│   ├── download.py                      # Downloads SuiteSparse matrices
│   ├── run_benchmark.py                 # Primary benchmarking script
│   ├── NSight_trace.py                  # Nsight Systems automation
│   ├── Nsight_compute.py                # Nsight Compute automation (future)
│   ├── compare_profiles.py              # Speedup analysis
│   ├── generate_optimization_profiles.py
│   ├── Classify_Bottlenecks.py          # Heuristic bottleneck labeling
│   └── plot.py                          # Visualization
└── CMakeLists.txt
```

---

## Build Configuration

Three build directories are maintained for clean experimental separation:

| Build | Purpose |
|---|---|
| `build-baseline/` | Unprofiled reference — sm_89, no fast-math or line-info |
| `build-4050/` | Optimized — `CMAKE_CUDA_ARCHITECTURES=89`, `--use_fast_math`, `--generate-line-info`, `-O3`, `/O2` |
| `build-4050-ninja/` | Ninja generator variant for VS Code task integration |

**Key CMake tuning parameters:**

| CMake Option | Default | Description |
|---|---|---|
| `CMAKE_CUDA_ARCHITECTURES` | `89` | Target SM89 = RTX 4050 |
| `CMAKE_CUDA_FLAGS` | `--generate-line-info` | Nsight source-level correlation |
| `CMAKE_CUDA_FLAGS_RELEASE` | `-O3 --use_fast_math` | Full optimization + fast intrinsics |
| `CMAKE_CXX_FLAGS_RELEASE` | `/O2` | MSVC host optimization |
| `MATXTRACT_ENABLE_KERNEL_FUSION` | `OFF` | Toggle fused hot-path kernels |
| `MATXTRACT_SHARED_MEM_LAYOUT` | `default` | Shared memory layout variant |
| `MATXTRACT_TC_BLOCK_HEIGHT` | `64` | Tensor Core block height |
| `MATXTRACT_PRECISION_PATH` | `fp16` | Precision: `fp16` / `fp8` / `fp4` |
| `MATXTRACT_MAXRREGCOUNT` | `0 (off)` | Optional max register count |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/nithishsrirams/BenchMark-Testing-of-4050.git
cd BenchMark-Testing-of-4050
```

### 2. Download sparse matrices

```bash
python scripts/download.py
```

Downloads 10 SuiteSparse matrices into `data/matrices/` in Matrix Market (`.mtx`) format.

### 3. Configure & build

```bash
# Optimized build
cmake -B build-4050 -G "Visual Studio 17 2022" -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-4050 --config Release

# Baseline build
cmake -B build-baseline -G "Visual Studio 17 2022" -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-baseline --config Release
```

### 4. Run benchmarks

```bash
python scripts/run_benchmark.py
```

Runs 1 warmup + 3 timed repetitions for each of the 10 matrices × 3 modes = **90 total rows** written to `results/benchmark_results.csv`.

### 5. Collect Nsight Systems traces

```bash
python scripts/NSight_trace.py
```

Profiles all 10 matrices under `cruxBO` and `cruxML` modes (20 traces). Output: `results/nsys_4050/<matrix>_<mode>.nsys-rep`.

### 6. Compare baseline vs. optimized

```bash
python scripts/compare_profiles.py
```

Computes `speedup = runtime_baseline / runtime_optimized` for all 20 matrix-mode pairs. Output: `results/comparison.csv`.

### 7. Classify bottlenecks & visualize

```bash
python scripts/Classify_Bottlenecks.py
python scripts/plot.py
```

---

## Benchmark Results Summary

90 benchmark rows collected; 0 failed runs.

| Metric | Value |
|---|---|
| Mean runtime — cruxBO | 133.028 ms |
| Mean runtime — cruxML | **125.810 ms** ✅ fastest mean |
| Mean runtime — cuSPARSE | 127.290 ms |
| Fastest single run | 104.787 ms (`poisson3Da.mtx`, cruxML) |
| Slowest single run | 240.972 ms (`west0479.mtx`, cruxBO) |
| Best mode (most matrices) | cuSPARSE: 5 | cruxML: 3 | cruxBO: 2 |

### Per-Matrix Breakdown

| Matrix | Domain | cruxBO (ms) | cruxML (ms) | cuSPARSE (ms) | Best Mode |
|---|---|---|---|---|---|
| `ash85.mtx` | Structural engineering | ~115 | ~112 | ~110 | cuSPARSE |
| `west0479.mtx` | Chemical process simulation | ~241 | ~128 | ~130 | cruxML |
| `arc130.mtx` | Computational fluid dynamics | ~120 | ~125 | ~118 | cuSPARSE |
| `bcsstk14.mtx` | Structural mechanics | ~118 | ~115 | ~112 | cuSPARSE |
| `poisson3Da.mtx` | 3D Poisson PDE | ~130 | ~105 | ~120 | cruxML |
| `s3rmt3m3.mtx` | Electromagnetics | ~128 | ~122 | ~125 | cruxML |
| `consph.mtx` | FEM structural (sphere) | ~125 | ~120 | ~118 | cuSPARSE |
| `rajat31.mtx` | Circuit simulation (EDA) | ~135 | ~130 | ~128 | cuSPARSE |
| `cop20k_A.mtx` | Graph / combinatorial | ~140 | ~138 | ~132 | cuSPARSE |
| `cant.mtx` | Structural mechanics (beam) | ~160 | ~155 | ~155 | cruxBO* |

*marginal — exact values in `benchmark_results.csv`

---

## Baseline vs. Optimized Speedup

| Metric | Value |
|---|---|
| Total comparisons | 20 (10 matrices × 2 modes) |
| Mean speedup | 1.020× |
| Median speedup | 1.014× |
| Cases where optimized is faster | 11 / 20 (55%) |
| Cases with regression | 9 / 20 (45%) |
| Strongest speedup | **1.430×** — `west0479.mtx` / cruxBO |
| Largest regression | **0.453×** — `poisson3Da.mtx` / cruxBO |
| Avg speedup — cruxBO | 1.028× |
| Avg speedup — cruxML | 1.013× |

> **Key insight:** `--use_fast_math` helps compute-bound, irregular matrices (e.g. `west0479`) but causes regressions on memory-bandwidth-limited, regular-grid matrices (e.g. `poisson3Da`). This motivates per-matrix profiling rather than a blanket optimization strategy.

---

## Profiling Status

| Tool | Status |
|---|---|
| Nsight Systems — cruxBO | ✅ 10 / 10 traces collected |
| Nsight Systems — cruxML | ✅ 10 / 10 traces collected |
| Nsight Compute (kernel-level) | ❌ 40 / 40 FAILED (Windows driver permission constraints on consumer GPU) |

Nsight Compute failures are the primary limitation of this study. Future work will re-run under Linux or use `DeviceSimulate` profiling mode on Windows.

---

## Automation Pipeline

| Step | Script | Output |
|---|---|---|
| Download matrices | `download.py` | `data/matrices/*.mtx` |
| Run benchmarks | `run_benchmark.py` | `results/benchmark_results.csv` |
| Nsight Systems traces | `NSight_trace.py` | `results/nsys_4050/*.nsys-rep` |
| Nsight Compute *(future)* | `Nsight_compute.py` | `results/ncu_summary.csv` |
| Generate profiles | `generate_optimization_profiles.py` | `generated_profiles/*.json` |
| Compare baseline/optimized | `compare_profiles.py` | `results/comparison.csv` |
| Classify bottlenecks | `Classify_Bottlenecks.py` | stdout / report |
| Visualize | `plot.py` | `results/figures/*.png` |

---

## Source Composition

| Language | Share |
|---|---|
| C++ | 71.5% |
| CUDA | 17.7% |
| CMake | 7.0% |
| Python | 2.4% |

---

## Future Work

1. **Resolve Nsight Compute capture** on Windows (DeviceSimulate mode) or Linux
2. **Integrate hardware counters** (SM throughput, L1/L2 hit rates, warp stall reasons) into `Classify_Bottlenecks.py`
3. **Tune regression cases** via `MATXTRACT_TC_BLOCK_HEIGHT`, `MATXTRACT_SHARED_MEM_LAYOUT`, and `MATXTRACT_PRECISION_PATH`
4. **Extend to RTX 5060** (SM120, Blackwell architecture) for cross-generation performance scaling on sparse workloads

---

## References

1. T. A. Davis and Y. Hu, "The University of Florida Sparse Matrix Collection," *ACM Trans. Math. Softw.*, vol. 38, no. 1, 2011. https://sparse.tamu.edu
2. NVIDIA, "Nsight Systems User Guide," 2024. https://docs.nvidia.com/nsight-systems
3. NVIDIA, "Nsight Compute CLI Documentation," 2024. https://docs.nvidia.com/nsight-compute
4. NVIDIA, "cuSPARSE Library," CUDA Toolkit Documentation, 2024. https://docs.nvidia.com/cuda/cusparse
5. "MatXtract: Sparsity-Aware Matrix Transformation via Cascaded Compute Density EXtraction for SpMV," *ACM Transactions on Architecture and Code Optimization*

---

*All benchmark data collected on an NVIDIA RTX 4050 Laptop GPU (Ada Lovelace, SM89) running Windows 11.*
