"""Low-rate evasion sweep on N-BaIoT"""

import json
import sys
from pathlib import Path

import numpy as np

from src.evaluate import build_detector

RATES = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001,
         5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5, 0.0]
N = 5000  # sampled pairs per attack
HOST_GROUPS = {"MI_dir", "H"}


def _layout(columns):
    """Map (group, decay) -> {stat: column index}, from names like 'HH_jit_L0.1_mean'."""
    layout = {}
    for i, c in enumerate(columns):
        group, rest = c.split("_L")
        decay, stat = rest.split("_", 1)
        layout.setdefault((group, decay), {})[stat] = i
    for (group, _), stats in layout.items():
        if group in HOST_GROUPS:
            assert {"weight", "mean", "variance"} <= stats.keys(), (group, stats.keys())
    return layout


def mix(benign: np.ndarray, attack: np.ndarray, r: float, layout) -> tuple[np.ndarray, np.ndarray]:
    """Return (benign-packet rows, attack-packet rows) while an attack runs at rate r."""
    b_rows, a_rows = benign.copy(), attack.copy()
    for (group, _), s in layout.items():
        w, m = s["weight"], s["mean"]
        if group in HOST_GROUPS:
            v = s["variance"]
            wb, wa = benign[:, w], r * attack[:, w]
            ls = wb * benign[:, m] + wa * attack[:, m]
            ss = wb * (benign[:, v] + benign[:, m] ** 2) + wa * (attack[:, v] + attack[:, m] ** 2)
            wt = wb + wa
            mu = ls / wt
            var = np.maximum(ss / wt - mu ** 2, 0)  # clip float error below zero
            for rows in (b_rows, a_rows):
                rows[:, w], rows[:, m], rows[:, v] = wt, mu, var
        else:
            a_rows[:, w] = r * attack[:, w]
    return b_rows, a_rows


def sweep(device: int, detector: str, seed: int = 0) -> dict:
    score, threshold, test, attacks = build_detector(device, detector, seed)
    layout = _layout(list(test.columns))
    rng = np.random.default_rng(seed)
    # Benign side from test only, so nothing here touched the threshold.
    benign = test.to_numpy()[rng.integers(len(test), size=N)]
    out = {}
    for name, df in attacks.items():
        attack = df.to_numpy()[rng.integers(len(df), size=N)]
        out[name] = {}
        for r in RATES:
            b_rows, a_rows = mix(benign, attack, r, layout)
            out[name][str(r)] = {
                "attack_rows": float((score(a_rows) > threshold).mean()),
                "benign_rows": float((score(b_rows) > threshold).mean()),
            }
    return out


if __name__ == "__main__":
    device, detector = int(sys.argv[1]), sys.argv[2]
    res = sweep(device, detector)
    out = Path("results/lowrate") / f"{detector}_device{device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": device, "detector": detector, "rates": RATES, "detection": res}, indent=2))
    print("rate:          " + " ".join(f"{r:>6}" for r in RATES))
    for name, curve in res.items():
        print(f"{name:14s} " + " ".join(f"{c['benign_rows']:6.2f}" for c in curve.values()))
    print(f"saved {out}")