"""Run on the Pi: replay saved rows through ONE exported model and measure it.

Needs only numpy. Put this file, the model .npz and simulated_inputs.csv in one folder.
Usage:    python3 simulate_models_on_pi.py MODEL.npz [REPLAY.csv]   (default: simulated_inputs.csv)
Every run adds a line to pi_results.json (or pi_results.txt if json is missing).
Run each model in its own process so the memory number is that model's alone:
    for m in autoencoder.npz pca_4_w1.npz; do python3 simulate_models_on_pi.py $m; done
"""

import csv
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

WINDOW = 25  # alert when more than half of the last 25 rows are flagged
here = Path(__file__).resolve().parent


def mem_kb(field):
    """Memory of this process in KB from Linux (VmHWM = peak, VmRSS = now)."""
    try:
        for line in open("/proc/self/status"):
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


mem_start = mem_kb("VmRSS")  # numpy loaded, model not yet

name = sys.argv[1]
m = np.load(here / name)
kind = str(m["kind"]) if "kind" in m.files else "ae"  # the first export had no "kind"
cols = m["cols"] if "cols" in m.files else None
mean, scale = m["mean"].astype(np.float32), m["scale"].astype(np.float32)
threshold = float(m["threshold"])

if kind == "ae":
    n = sum(1 for k in m.files if re.fullmatch(r"w\d+", k))
    layers = [(m[f"w{i}"], m[f"b{i}"]) for i in range(n)]

    def score(x):
        y = x
        for i, (w, b) in enumerate(layers):
            y = w @ y + b
            if i < len(layers) - 1:
                y = np.tanh(y)
        return float(np.mean((y - x) ** 2))
elif kind == "pca":
    C, mu = m["components"], m["center"]

    def score(x):
        r = C.T @ (C @ (x - mu)) + mu
        return float(np.mean((x - r) ** 2))
elif kind == "kmeans":
    centers = m["centers"]
    score = lambda x: float(np.sqrt(((centers - x) ** 2).sum(1)).min())
elif kind == "ocsvm":
    ref, v, off, gamma = m["ref"], m["v"], float(m["off"]), float(m["gamma"])

    def score(x):
        k = np.exp(-gamma * ((ref - x) ** 2).sum(1))
        return -float(v @ k - off)
else:
    sys.exit(f"unknown model kind {kind!r}")

recent = deque(maxlen=WINDOW)
alerting, first_attack, first_alert = False, None, None
false_alerts = 0
flags = {"normal": [0, 0], "attack": [0, 0]}  # [flagged, total]
times = []

replay = sys.argv[2] if len(sys.argv) > 2 else "simulated_inputs.csv"
with open(here / replay, newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for n_row, line in enumerate(reader, 1):
        raw = np.array(line[:-1], dtype=np.float32)
        label = line[-1]  # for reporting only; the model never sees it
        group = "normal" if label == "normal" else "attack"
        if group == "attack" and first_attack is None:
            first_attack = n_row

        t0 = time.perf_counter()
        x = ((raw if cols is None else raw[cols]) - mean) / scale
        flagged = score(x) > threshold
        times.append(time.perf_counter() - t0)

        flags[group][0] += flagged
        flags[group][1] += 1
        recent.append(flagged)
        now = len(recent) == WINDOW and sum(recent) > WINDOW / 2
        if now != alerting:
            alerting = now
            print(f"row {n_row:5d}  {'ALERT' if now else 'clear'}  (true traffic: {label})")
            if now and group == "normal":
                false_alerts += 1
            if now and group == "attack" and first_alert is None:
                first_alert = n_row

ms = np.array(times) * 1000
rate = lambda g: flags[g][0] / max(flags[g][1], 1)
result = {
    "model": name, "replay": replay, "kind": kind, "n_features": len(mean), "file_kb": round((here / name).stat().st_size / 1000, 1),
    "ms_per_row_mean": round(float(ms.mean()), 4), "ms_per_row_p99": round(float(np.percentile(ms, 99)), 4),
    "ms_per_row_max": round(float(ms.max()), 4),
    "mem_start_kb": mem_start, "mem_peak_kb": mem_kb("VmHWM"),
    "flag_rate_normal": round(rate("normal"), 4), "flag_rate_attack": round(rate("attack"), 4),
    "false_alert_episodes": false_alerts,
    "alert_delay_rows": None if first_alert is None else first_alert - first_attack + 1,
    "rows": len(ms), "window": WINDOW,
}
print(result)
try:
    import json
    path = here / "pi_results.json"
    old = json.loads(path.read_text()) if path.exists() else []
    path.write_text(json.dumps(old + [result], indent=1))
except ImportError:
    with open(here / "pi_results.txt", "a") as f:
        f.write(repr(result) + "\n")
