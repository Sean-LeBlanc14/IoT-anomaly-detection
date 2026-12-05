"""Reduce each low-rate curve to its detection floor and compare detectors.

Floor = lowest attack rate still detected on >= 50% of benign rows. Lower is
better: the attacker must slow down further to evade.
"""

import glob
import json

import numpy as np
import pandas as pd

LEVEL = 0.5

rows = []
for f in glob.glob("results/lowrate/*.json"):
    r = json.load(open(f))
    for attack, curve in r["detection"].items():
        detected = [float(rate) for rate, c in curve.items()
                    if float(rate) > 0 and c["benign_rows"] >= LEVEL]
        # inf = never reaches 50% even at full rate (isolation forest's blind spot).
        floor = min(detected) if detected else np.inf
        rows.append({"det": r["detector"], "dev": r["device"], "attack": attack, "floor": floor})

df = pd.DataFrame(rows)
# Median across devices so one odd device doesn't dominate; shown as log10 so
# a 1-point gap means a 10x slower attack is needed to evade.
table = df.pivot_table(index="det", columns="attack", values="floor", aggfunc="median")
pd.set_option("display.width", 250)
print("median log10 detection floor across devices (lower = detects weaker attacks)")
print(np.log10(table).round(2))
print("\nwins per detector (lowest floor for a device/attack pair, ties shared):")
nf = df[df["det"] != "iforest"]
best = nf.groupby(["dev", "attack"])["floor"].transform("min")
print(nf[nf["floor"] == best]["det"].value_counts())