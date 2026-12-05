"""Training-window poisoning sweep."""

import json
import sys
from pathlib import Path

from src.data import DATA_DIR
from src.evaluate import build_detector

FRACS = [0.0, 0.001, 0.01, 0.05, 0.1]

POISONS = ["gafgyt.scan", "gafgyt.combo", "mirai.scan", "mirai.syn"]


def sweep(device: int, detector: str, seed: int = 0) -> dict:
    out = {}
    for poison in POISONS:
        if not (DATA_DIR / f"{device}.{poison}.csv").exists():
            continue
        out[poison] = {}
        for frac in FRACS:
            score, threshold, test, attacks = build_detector(device, detector, seed, poison, frac)
            res = {"fpr": float((score(test) > threshold).mean())}
            for name, df in attacks.items():
                res[name] = float((score(df) > threshold).mean())
            out[poison][str(frac)] = res
    return out


if __name__ == "__main__":
    device, detector = int(sys.argv[1]), sys.argv[2]
    res = sweep(device, detector)
    out = Path("results/poison") / f"{detector}_device{device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": device, "detector": detector, "fracs": FRACS, "results": res}, indent=2))
    print("frac:           " + " ".join(f"{f:>6}" for f in FRACS))
    for poison, curve in res.items():
        print(f"{poison:14s} " + " ".join(f"{c[poison]:6.2f}" for c in curve.values()))
    print(f"saved {out}")