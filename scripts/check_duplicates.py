"""Unique-row counts per attack file; backs the gafgyt.tcp/udp exclusion."""

from src.data import DATA_DIR, DEVICES
import pandas as pd

for d in DEVICES:
    counts = []
    for p in sorted(DATA_DIR.glob(f"{d}.*.csv")):
        name = p.name.split(".", 1)[1].removesuffix(".csv")
        if name == "benign":
            continue
        df = pd.read_csv(p, dtype="float32")
        counts.append(f"{name}:{len(df.drop_duplicates())}/{len(df)}")
    print(f"dev{d}  " + "  ".join(counts))