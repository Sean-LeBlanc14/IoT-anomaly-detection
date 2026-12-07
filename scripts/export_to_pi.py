"""Train one detector on the laptop and save the file the Pi needs.

Run from the repo's main folder:
    python -m scripts.export_to_pi DEVICE DETECTOR [--size N] [--features NAME]

DETECTOR is ae, pca, kmeans or ocsvm (isolation forest is not supported).
--size   ae: hidden layer widths, e.g. 86,57,38,28 or just 8 (default: the repo's
         full network); others: components / clusters / reference points
         (default: the biggest in src/benchmark.py GRID)
--features  one of the names in src/benchmark.py FEATURE_SETS (default: all)

Examples:
    python -m scripts.export_to_pi 1 pca
    python -m scripts.export_to_pi 1 pca --size 4 --features w1
    python -m scripts.export_to_pi 1 ae --size 8

Writes results/pi/<detector>_<size>_<features>.npz. If results/pi/simulated_inputs.csv
does not exist yet, it also writes it (500 normal rows, 500 attack rows, 500 normal).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.benchmark import FEATURE_SETS, GRID, build
from src.data import load_device, split_benign
from src.evaluate import THRESHOLD_PCT

ROWS = 500

ap = argparse.ArgumentParser()
ap.add_argument("device", type=int)
ap.add_argument("detector", choices=["ae", "pca", "kmeans", "ocsvm"])
ap.add_argument("--size", default=None)
ap.add_argument("--features", default="all", choices=list(FEATURE_SETS))
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

if a.size is None:
    cfg = GRID[a.detector][0]
elif a.detector == "ae":
    cfg = {"hidden": [int(x) for x in a.size.split(",")]}
else:
    cfg = {"k": int(a.size)}
size_tag = "-".join(map(str, cfg["hidden"])) if a.detector == "ae" else str(cfg["k"])

benign, attacks = load_device(a.device)
train, val, test = split_benign(benign)
cols = [i for i, c in enumerate(benign.columns) if FEATURE_SETS[a.features](c)]

# Same steps as src/benchmark.py: scale on training rows, train, set the alarm line on val.
scaler = StandardScaler().fit(train.to_numpy()[:, cols])
tx = lambda x: scaler.transform(x[:, cols]).astype(np.float32)
native, fast, n_bytes, params = build(a.detector, cfg, tx(train.to_numpy()), a.seed)
threshold = float(np.percentile(native(tx(val.to_numpy())), THRESHOLD_PCT))
n_bytes += (len(cols) * 2) * 4

out = Path("results") / "pi"
out.mkdir(parents=True, exist_ok=True)
path = out / f"{a.detector}_{size_tag}_{a.features}.npz"
np.savez(path,
         kind=a.detector, device=a.device, cols=np.array(cols),
         mean=scaler.mean_.astype(np.float32), scale=scaler.scale_.astype(np.float32),
         threshold=np.float32(threshold), **params)
print(f"saved {path}  ({len(cols)} features, about {n_bytes / 1000:.1f} KB of numbers, "
      f"file {path.stat().st_size / 1000:.1f} KB)")

csv_path = out / "simulated_inputs.csv"
if csv_path.exists():
    print(f"kept existing {csv_path} (it must be from device {a.device} to match)")
else:
    name = "mirai.syn" if "mirai.syn" in attacks else next(iter(attacks))
    parts = [(test.iloc[:ROWS], "normal"), (attacks[name].iloc[:ROWS], name),
             (test.iloc[ROWS:2 * ROWS], "normal")]
    pd.concat([df.assign(label=label) for df, label in parts]).to_csv(csv_path, index=False)
    print(f"saved {csv_path}")
