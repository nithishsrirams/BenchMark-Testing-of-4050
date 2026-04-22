import csv
import subprocess
from pathlib import Path

# ---- EDIT THESE ----
PROJECT_ROOT = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract")
EXE = PROJECT_ROOT / "build-4050" / "Release" / "matxtract.exe"
MATRIX_DIR = PROJECT_ROOT / "data" / "matrices"
OUT_DIR = PROJECT_ROOT / "results" / "nsys_4050"
OUT_CSV = OUT_DIR / "nsys_4050_traces.csv"

MODE_ARGS = {
    "cruxBO": ["--mode", "cruxBO"],
    "cruxML": ["--mode", "cruxML"],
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

def main():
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
                "status": "missing_matrix",
                "trace_file": "",
                "returncode": "",
            })
            continue

        for mode, extra_args in MODE_ARGS.items():
            trace_base = OUT_DIR / f"{matrix_name.replace('.mtx', '')}_{mode}"
            trace_file = str(trace_base) + ".nsys-rep"

            cmd = [
                "nsys", "profile",
                "--trace=cuda,nvtx",
                "--force-overwrite=true",
                "--output", str(trace_base),
                str(EXE),
                *extra_args,
                "--input", str(matrix_path),
            ]

            print(f"[RUN] {matrix_name} | {mode}")
            proc = subprocess.run(cmd)

            rows.append({
                "matrix": matrix_name,
                "mode": mode,
                "status": "ok" if proc.returncode == 0 else "failed",
                "trace_file": trace_file,
                "returncode": proc.returncode,
            })

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["matrix", "mode", "status", "trace_file", "returncode"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved trace log to: {OUT_CSV}")

if __name__ == "__main__":
    main()