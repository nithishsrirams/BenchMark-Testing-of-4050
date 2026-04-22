import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

CSV_FILE = Path(r"C:\Users\NITHISH SRIRAM SRINI\MatXtract\results\benchmark_results.csv")
OUT_PNG = Path(r"./results/baseline_4050_plot.png")

df = pd.read_csv(CSV_FILE)

# Keep only successful runs
df = df[df["returncode"] == 0].copy()

# Average runtime by matrix and mode
summary = df.groupby(["matrix", "mode"], as_index=False)["runtime_ms"].mean()

pivot = summary.pivot(index="matrix", columns="mode", values="runtime_ms")
pivot.plot(kind="bar", figsize=(12, 6))

plt.ylabel("Runtime (ms)")
plt.title("MatXtract Baseline Runtime Comparison")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200)
plt.show()

print(f"Saved plot to {OUT_PNG}")