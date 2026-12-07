"""Summarize results/benchmark: size vs accuracy for every detector.

Run from the repo's main folder:   python -m scripts.summarize_benchmark
Prints three tables and saves results/benchmark_size_vs_accuracy.png.

All accuracy numbers are the MEDIAN across devices of each device's WORST attack,
so one hard attack or one odd device cannot hide.
"""

import glob
import json

import numpy as np
import pandas as pd

TOL = 0.01          # "similar accuracy" = within this of the biggest model's score
MAX_FPR = 0.02      # and false alarms (on normal rows) must stay under this
METRIC = "min_recall"

rows = []
for f in glob.glob("results/benchmark/*.json"):
    r = json.load(open(f))
    for run in r["runs"]:
        rows.append({"device": r["device"], **{k: v for k, v in run.items()
                     if not isinstance(v, dict)}})
df = pd.DataFrame(rows)
if df.empty:
    raise SystemExit("no results/benchmark/*.json yet; run python -m src.benchmark DEVICE DETECTOR")
pd.set_option("display.width", 250)
pd.set_option("display.max_rows", 500)

cols = ["size_kb", "fpr", "min_recall", "min_recall_strict", "min_auc", "latency_ms_mean"]
t = (df.groupby(["detector", "features", "label"], sort=False)
       .agg(devices=("device", "nunique"), **{c: (c, "median") for c in cols})
       .reset_index())

print("=== 1. Size sweep, all 115 features (median across devices) ===")
print(t[t.features == "all"].drop(columns="features").round(4).to_string(index=False))

print("\n=== 2. Smallest model that stays within", TOL, "of that detector's biggest model ===")
best = []
for det, g in t[t.features == "all"].groupby("detector", sort=False):
    base = g.iloc[0]  # biggest setting is listed first
    ok = g[(g[METRIC] >= base[METRIC] - TOL) & (g.fpr <= MAX_FPR)]
    pick = ok.sort_values("size_kb").iloc[0]
    best.append({"detector": det, "biggest": base.label, "biggest_kb": base.size_kb,
                 "smallest_ok": pick.label, "smallest_kb": pick.size_kb,
                 "shrink_x": base.size_kb / pick.size_kb, METRIC: pick[METRIC]})
print(pd.DataFrame(best).round(3).to_string(index=False))

print("\n=== 3. Fewer features (each detector's smallest setting that fits, per feature set) ===")
feat = []
for (det, fs), g in t.groupby(["detector", "features"], sort=False):
    base = t[(t.detector == det) & (t.features == "all")].iloc[0]
    ok = g[(g[METRIC] >= base[METRIC] - TOL) & (g.fpr <= MAX_FPR)]
    if ok.empty:
        feat.append({"detector": det, "features": fs, "smallest_ok": "none within tolerance"})
    else:
        p = ok.sort_values("size_kb").iloc[0]
        feat.append({"detector": det, "features": fs, "smallest_ok": p.label,
                     "size_kb": p.size_kb, METRIC: p[METRIC], "fpr": p.fpr})
print(pd.DataFrame(feat).round(4).to_string(index=False))

if (df[METRIC] > 0.995).mean() > 0.8:
    print("\nNOTE: most runs score above 0.995, so accuracy barely separates the models.")
    print("Lean on size, speed, min_recall_strict, min_auc and the low-rate results.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, m, title in [(axes[0], "min_recall", "Worst-attack recall"),
                         (axes[1], "min_auc", "Worst-attack AUC (threshold-free)")]:
        for det, g in t[t.features == "all"].groupby("detector", sort=False):
            g = g.sort_values("size_kb")
            ax.plot(g.size_kb, g[m], marker="o", label=det)
        ax.set_xscale("log")
        ax.set_xlabel("model size (KB, log scale)")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.suptitle("Model size vs. detection (median across devices)")
    fig.tight_layout()
    fig.savefig("results/benchmark_size_vs_accuracy.png", dpi=150)
    print("\nsaved results/benchmark_size_vs_accuracy.png")
except ImportError:
    print("\n(install matplotlib to also get the chart)")
