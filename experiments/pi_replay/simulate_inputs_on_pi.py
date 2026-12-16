"""Run on the Pi: feed saved rows to the model one at a time, like live readings.

Needs only numpy, plus autoencoder.npz and simulated_inputs.csv in the same folder.
Usage:  python3 simulate_inputs_on_pi.py
"""

import csv
import time
from collections import deque
from pathlib import Path

import numpy as np

WINDOW = 25   # alert when more than half of the last 25 rows are flagged
DELAY = 0.01  # seconds between simulated readings

here = Path(__file__).resolve().parent
m = np.load(here / "autoencoder.npz")
n_layers = sum(1 for k in m.files if k.startswith("w"))
weights = [(m[f"w{i}"], m[f"b{i}"]) for i in range(n_layers)]
mean, scale, threshold = m["mean"], m["scale"], float(m["threshold"])


def score(row):
    """How badly the model rebuilds this row (higher = stranger)."""
    x = ((row - mean) / scale).astype(np.float32)
    y = x
    for i, (w, b) in enumerate(weights):
        y = w @ y + b
        if i < n_layers - 1:
            y = np.tanh(y)
    return float(np.mean((y - x) ** 2))


recent = deque(maxlen=WINDOW)
alerting = False
times = []

with open(here / "simulated_inputs.csv", newline="") as f:
    reader = csv.reader(f)
    next(reader)  # header
    for n, line in enumerate(reader, 1):
        row = np.array(line[:-1], dtype=np.float32)
        label = line[-1]  # only for printing; the model never sees it

        start = time.perf_counter()
        flagged = score(row) > threshold
        times.append(time.perf_counter() - start)

        recent.append(flagged)
        now = len(recent) == WINDOW and sum(recent) > WINDOW / 2
        if now != alerting:
            alerting = now
            print(f"row {n:5d}  {'ALERT' if now else 'clear'}  (true traffic: {label})")
        time.sleep(DELAY)

print(f"done: {len(times)} rows, average {np.mean(times) * 1000:.3f} ms per row")
