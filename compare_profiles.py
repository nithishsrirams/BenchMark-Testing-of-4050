import subprocess
import time
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import shutil

# ----------------------------
# Paths and tool resolution
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
BASELINE_EXE = PROJECT_ROOT / "build-profiles" / "baseline_sm89" / "Release" / "matxtract.exe"
OPTIMIZED_EXE = PROJECT_ROOT / "build-profiles" / "optimized_sm89" / "Release" / "matxtract.exe"

MATRIX_DIR = PROJECT_ROOT / "data" / "matrices"
RESULTS_DIR = PROJECT_ROOT / "results" / "comparison"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_tool(name: str, known_path: Path | None = None) -> str:
    """Return an executable path for a tool."""
    if known_path is not None and known_path.is_file():
        return str(known_path)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required tool not found: {name}")


NSYS = resolve_tool(
    "nsys",
    PROJECT_ROOT / Path(r"C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.6.3\target-windows-x64\nsys.exe"),
)
NCU = resolve_tool(
    "ncu",
    PROJECT_ROOT / Path(r"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.1.1\target\windows-desktop-win7-x64\ncu.exe"),
)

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

MODES = ["cruxBO", "cruxML"]


# ----------------------------
# Helper to run program
# ----------------------------
def run_exec(exe, matrix, mode):
    cmd = [str(exe), "--mode", mode, "--input", str(matrix)]

    start = time.perf_counter()
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    end = time.perf_counter()

    return (end - start) * 1000  # ms


# ----------------------------
# Helper to run nsys
# ----------------------------
def run_nsys(exe, matrix, mode, tag):
    out_file = RESULTS_DIR / f"{matrix.stem}_{mode}_{tag}"

    cmd = [
        NSYS, "profile",
        "--trace=cuda,nvtx",
        "--force-overwrite=true",
        "-o", str(out_file),
        str(exe),
        "--mode", mode,
        "--input", str(matrix)
    ]

    subprocess.run(cmd, check=False)


# ----------------------------
# Helper to run ncu
# ----------------------------
def run_ncu(exe, matrix, mode, tag):
    out_file = RESULTS_DIR / f"{matrix.stem}_{mode}_{tag}"

    cmd = [
        NCU,
        "--set", "full",
        "--force-overwrite=true",
        "-o", str(out_file),
        str(exe),
        "--mode", mode,
        "--input", str(matrix)
    ]

    subprocess.run(cmd, check=False)


# ----------------------------
# Main comparison loop
# ----------------------------
def main():
    if not BASELINE_EXE.exists():
        raise FileNotFoundError(f"Baseline executable not found: {BASELINE_EXE}")
    if not OPTIMIZED_EXE.exists():
        raise FileNotFoundError(
            f"Optimized executable not found: {OPTIMIZED_EXE}\n"
            "Build it first (for example in build-profiles/optimized_sm89)."
        )

    results = []

    for matrix_name in MATRICES:
        matrix = MATRIX_DIR / matrix_name

        for mode in MODES:
            print(f"\nRunning {matrix_name} | {mode}")

            # ---- Baseline ----
            t_base = run_exec(BASELINE_EXE, matrix, mode)
            run_nsys(BASELINE_EXE, matrix, mode, "baseline")
            run_ncu(BASELINE_EXE, matrix, mode, "baseline")

            # ---- Optimized ----
            t_opt = run_exec(OPTIMIZED_EXE, matrix, mode)
            run_nsys(OPTIMIZED_EXE, matrix, mode, "optimized")
            run_ncu(OPTIMIZED_EXE, matrix, mode, "optimized")

            speedup = t_base / t_opt if t_opt > 0 else 0

            results.append({
                "matrix": matrix_name,
                "mode": mode,
                "baseline_ms": round(t_base, 3),
                "optimized_ms": round(t_opt, 3),
                "speedup": round(speedup, 3)
            })

    # ----------------------------
    # Save table
    # ----------------------------
    df = pd.DataFrame(results)
    csv_path = RESULTS_DIR / "comparison.csv"
    df.to_csv(csv_path, index=False)

    print(f"\nSaved table → {csv_path}")

    # ----------------------------
    # Plot graph
    # ----------------------------
    plot_graph(df)


# ----------------------------
# Plotting
# ----------------------------
def plot_graph(df):
    for mode in MODES:
        subset = df[df["mode"] == mode]

        x = subset["matrix"]
        baseline = subset["baseline_ms"]
        optimized = subset["optimized_ms"]

        plt.figure()
        plt.plot(x, baseline, marker='o', label="Baseline")
        plt.plot(x, optimized, marker='o', label="Optimized")

        plt.xticks(rotation=45)
        plt.ylabel("Runtime (ms)")
        plt.title(f"{mode} Performance Comparison")
        plt.legend()
        plt.tight_layout()

        out_path = RESULTS_DIR / f"{mode}_comparison.png"
        plt.savefig(out_path)
        plt.close()

        print(f"Saved graph → {out_path}")


if __name__ == "__main__":
    main()