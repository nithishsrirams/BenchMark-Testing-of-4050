import csv
import subprocess
import time
from pathlib import Path

# ---- EDIT THESE ----
# change if needed
EXE = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract\build-4050\Release\matxtract.exe")  # your MatXtract binary
MATRIX_DIR = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract\data\matrices")
OUT_CSV = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract\results\benchmark_results.csv")

# Update these if your program uses different CLI flags
MODE_ARGS = {
    "cruxBO": ["--mode", "cruxBO"],
    "cruxML": ["--mode", "cruxML"],
    "cuSPARSE": ["--mode", "cuSPARSE"],
}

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

# Optional: warmup runs before timing
WARMUP = 1
REPEATS = 3


def run_command(cmd):
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return proc.returncode, elapsed_ms, proc.stdout.strip(), proc.stderr.strip()


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    # Build a lookup of matrix name -> full .mtx path by scanning recursively.
    matrix_lookup = {
        p.name: p
        for p in MATRIX_DIR.rglob("*.mtx")
    }

    rows = []
    for matrix_name in MATRICES:
        matrix_path = matrix_lookup.get(matrix_name)
        if matrix_path is None:
            print(f"[SKIP] Missing matrix: {matrix_name}")
            continue

        for mode, extra_args in MODE_ARGS.items():
            # warmup
            for _ in range(WARMUP):
                cmd = [str(EXE), *extra_args, "--input", str(matrix_path)]
                run_command(cmd)

            # timed repeats
            for rep in range(1, REPEATS + 1):
                cmd = [str(EXE), *extra_args, "--input", str(matrix_path)]
                code, elapsed_ms, stdout, stderr = run_command(cmd)

                rows.append({
                    "matrix": matrix_name,
                    "mode": mode,
                    "repeat": rep,
                    "returncode": code,
                    "runtime_ms": round(elapsed_ms, 3),
                    "stdout": stdout[:500],
                    "stderr": stderr[:500],
                })

                print(f"{matrix_name} | {mode} | rep {rep} | {elapsed_ms:.3f} ms | rc={code}")

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["matrix", "mode", "repeat", "returncode", "runtime_ms", "stdout", "stderr"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results to: {OUT_CSV}")


if __name__ == "__main__":
    main()