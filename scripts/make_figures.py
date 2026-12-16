"""Draw the report figures from saved results.

Writes PNGs to results/figures/:
    architecture.png   training and on-router detection pipeline
    lowrate.png        detection vs attack rate, per detector (results/lowrate/)
    poisoning.png      recall on the poisoned attack vs poisoned fraction (results/poison/)
    live_timeline.png  live packet test scores over time (results/live_packet_lab/long_run/)
"""

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("results/figures")
NAMES = {"ae": "Autoencoder", "pca": "PCA", "ocsvm": "One-class SVM",
         "kmeans": "K-means", "iforest": "Isolation forest"}


def lowrate():
    rows = []
    for f in glob.glob("results/lowrate/*.json"):
        r = json.load(open(f))
        for curve in r["detection"].values():
            for rate, c in curve.items():
                if float(rate) > 0:
                    rows.append((r["detector"], float(rate), c["benign_rows"]))
    df = pd.DataFrame(rows, columns=["det", "rate", "detected"])
    med = df.groupby(["det", "rate"])["detected"].median().reset_index()

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for det in ["ae", "pca", "ocsvm", "kmeans", "iforest"]:
        d = med[med.det == det].sort_values("rate")
        ax.plot(d.rate, d.detected, marker="o", markersize=3, label=NAMES[det])
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Attack rate (fraction of full speed)")
    ax.set_ylabel("Fraction of rows flagged")
    ax.set_title("Low-rate attacks (median over devices and attacks)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "lowrate.png", dpi=200)
    plt.close(fig)


def poisoning():
    rows = []
    for f in glob.glob("results/poison/pca_device*.json"):
        r = json.load(open(f))
        for poison, curve in r["results"].items():
            for frac, res in curve.items():
                rows.append((poison, float(frac), res[poison]))
    df = pd.DataFrame(rows, columns=["poison", "frac", "recall"])
    med = df.groupby(["poison", "frac"])["recall"].median().reset_index()
    fracs = sorted(med.frac.unique())

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for poison in sorted(med.poison.unique()):
        d = med[med.poison == poison].sort_values("frac")
        ax.plot(range(len(fracs)), d.recall, marker="o", label=poison)
    ax.set_xticks(range(len(fracs)), [f"{f * 100:g}%" for f in fracs])
    ax.set_xlabel("Share of training data replaced with the attack")
    ax.set_ylabel("Recall on that attack")
    ax.set_title("Training-data poisoning, PCA (median over 9 devices)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "poisoning.png", dpi=200)
    plt.close(fig)


def live_timeline():
    m = pd.read_csv("results/live_packet_lab/long_run/monitor_long.csv")
    m["t"] = m.timestamp_epoch - m.loc[m.test_phase == "burst", "timestamp_epoch"].min()
    burst = m[m.test_phase == "burst"]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.axvspan(burst.t.min(), burst.t.max(), alpha=0.15, label="Burst")
    ax.plot(m.t, m.score, ".", markersize=2, label="Packet score")
    ax.axhline(m.threshold.iloc[0], color="red", linestyle="--", label="Threshold")
    ax.axvline(m.loc[m.alert == 1, "t"].min(), color="black", linewidth=1, label="First alert")
    ax.set_xlabel("Seconds from start of burst")
    ax.set_ylabel("Anomaly score")
    ax.set_title("Live packet test on the Pi (synthetic traffic)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "live_timeline.png", dpi=200)
    plt.close(fig)


def architecture():
    rows = [
        ("Laptop", ["Normal traffic\n(N-BaIoT)", "Train model", "Set threshold", "Export model"]),
        ("Raspberry Pi", ["Capture\npackets", "Extract\n46 features", "Score\npacket", "Majority-vote\nalert"]),
    ]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    xs = [2.2, 4.2, 6.2, 8.2]
    boxes = []
    for y, (label, steps) in zip([3, 1], rows):
        ax.text(0.1, y, label, va="center", fontweight="bold")
        row = [ax.text(x, y, step, ha="center", va="center",
                       bbox=dict(boxstyle="round", facecolor="white", edgecolor="black"))
               for x, step in zip(xs, steps)]
        for a, b in zip(row, row[1:]):  # arrows attach to the box edges
            ax.annotate("", xy=(0, 0.5), xycoords=b, xytext=(1, 0.5), textcoords=a,
                        arrowprops=dict(arrowstyle="->"))
        boxes.append(row)
    ax.annotate("", xy=(0.5, 1), xycoords=boxes[1][2], xytext=(0.5, 0), textcoords=boxes[0][3],
                arrowprops=dict(arrowstyle="->"))
    ax.text(7.35, 2.0, "model file", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (architecture, lowrate, poisoning, live_timeline):
        fn()
        print("saved", OUT / f"{fn.__name__}.png")
