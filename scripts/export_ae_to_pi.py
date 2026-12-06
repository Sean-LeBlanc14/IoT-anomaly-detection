"""Run on the laptop: train the autoencoder and save what the Pi needs.

Usage (from the repo's main folder):  python -m scripts.export_ae_to_pi 1
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import autoencoder
from src.data import load_device, split_benign
from src.evaluate import THRESHOLD_PCT

ROWS = 500  # rows of each kind to replay on the Pi

device = int(sys.argv[1])
benign, attacks = load_device(device)
train, val, test = split_benign(benign)

# Same training steps as build_detector() uses for "ae"
scaler = StandardScaler().fit(train.to_numpy())
tx = lambda df: scaler.transform(df.to_numpy()).astype(np.float32)
model = autoencoder.fit(tx(train), seed=0)
threshold = np.percentile(autoencoder.score(model, tx(val)), THRESHOLD_PCT)

out = Path("results") / "pi"
out.mkdir(parents=True, exist_ok=True)

layers = [m for m in model.modules() if isinstance(m, autoencoder.nn.Linear)]
saved = {"mean": scaler.mean_, "scale": scaler.scale_, "threshold": threshold}
for i, layer in enumerate(layers):
    saved[f"w{i}"] = layer.weight.detach().numpy()
    saved[f"b{i}"] = layer.bias.detach().numpy()
np.savez(out / "autoencoder.npz", **saved)

# Replay file: unseen normal rows, then one attack, then normal again
name = "mirai.syn" if "mirai.syn" in attacks else next(iter(attacks))
parts = [(test.iloc[:ROWS], "normal"),
         (attacks[name].iloc[:ROWS], name),
         (test.iloc[ROWS:2 * ROWS], "normal")]
pd.concat([df.assign(label=label) for df, label in parts]).to_csv(
    out / "simulated_inputs.csv", index=False)

print(f"saved {out / 'autoencoder.npz'} and {out / 'simulated_inputs.csv'}")
