"""Summarize poisoning normal traffic with attack traffic"""

import glob
import json

import pandas as pd

MASK_FRAC = "0.05"  # fraction at which to show cross-attack masking

rows = []
for f in glob.glob("results/poison/*.json"):
    r = json.load(open(f))
    for poison, curve in r["results"].items():
        for frac, res in curve.items():
            for target, v in res.items():
                rows.append({"det": r["detector"], "dev": r["device"], "poison": poison,
                             "frac": float(frac), "target": target, "value": v})
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)

# Compare AE and PCA only on the devices both ran, so device mix doesn't bias it.
both = set(df[df.det == "ae"].dev)
direct = df[df.poison == df.target]
print("direct blinding: median recall on the poisoned attack (PCA, all devices)")
print(direct[direct.det == "pca"].pivot_table(index="poison", columns="frac", values="value", aggfunc="median").round(2))
print(f"\nAE vs PCA on devices {sorted(both)}")
print(direct[direct.dev.isin(both)].pivot_table(index=["poison", "det"], columns="frac", values="value", aggfunc="median").round(2))

print(f"\ncross-attack masking: median recall at {MASK_FRAC} poisoning (PCA); rows = poisoned with, cols = scored on")
m = df[(df.det == "pca") & (df.frac == float(MASK_FRAC))]
print(m.pivot_table(index="poison", columns="target", values="value", aggfunc="median").round(2))