"""Leave-one-device-out: can ONE shared model protect a device it has never seen?

For each held-out device H (1-9):
  - train one model on normal traffic from the OTHER 8 devices
    (each device's first third, sampled to at most TRAIN_CAP rows so no device dominates)
  - set the alarm line on those 8 devices' second thirds (sampled to VAL_CAP each)
  - test on ALL of H's normal traffic (false alarms) and H's attacks (catch rate)
H's data is never used for training or for setting the alarm line.

Run from the repo's main folder:
    python -m src.loo
    python -m src.loo --held-out 1 2 --detectors pca
Writes results/loo/{detector}_heldout{H}.json and a log to results/loo/loo.log.

Settings are deliberately small: the 2-time-window feature set (w2, 46 features) that
held up in the per-device benchmark, at three sizes per model, plus one reference run
with all 115 features at the middle size.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.benchmark import N_ATK, run_one
from src.data import DATA_DIR, EXCLUDED_ATTACKS, split_benign

TRAIN_CAP = 20_000   # max training rows taken from each of the 8 training devices
VAL_CAP = 10_000     # max alarm-line rows taken from each of the 8 training devices

GRID = {  # (feature set, size) pairs per detector
    "ae": [("w2", {"hidden": [8]}), ("w2", {"hidden": [16]}), ("w2", {"hidden": [32]}),
           ("all", {"hidden": [16]})],
    "pca": [("w2", {"k": 4}), ("w2", {"k": 8}), ("w2", {"k": 16}), ("all", {"k": 8})],
    "kmeans": [("w2", {"k": 4}), ("w2", {"k": 16}), ("w2", {"k": 64}), ("all", {"k": 16})],
}

log = logging.getLogger("loo")


def sample(arr, cap, rng):
    if len(arr) <= cap:
        return arr
    return arr[np.sort(rng.choice(len(arr), cap, replace=False))]  # keep time order


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--held-out", type=int, nargs="+", default=list(range(1, 10)))
    ap.add_argument("--detectors", nargs="+", choices=list(GRID), default=list(GRID))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out_dir = Path("results/loo")
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "loo.log")])
    log.info("=== start: %s", vars(a))
    t_all = time.time()

    # Normal traffic for every device, loaded once (about 250 MB in memory).
    benign, columns = {}, None
    for d in range(1, 10):
        df = pd.read_csv(DATA_DIR / f"{d}.benign.csv", dtype="float32")
        columns = list(df.columns)
        benign[d] = [p.to_numpy() for p in split_benign(df)]  # train, val, test thirds
        log.info("device %d normal rows: %d", d, len(df))

    for h in a.held_out:
        rng = np.random.default_rng(a.seed)
        others = [d for d in range(1, 10) if d != h]
        train = np.vstack([sample(benign[d][0], TRAIN_CAP, rng) for d in others])
        val = np.vstack([sample(benign[d][1], VAL_CAP, rng) for d in others])
        test = np.vstack(benign[h])  # every normal row of the unseen device
        attacks = {}
        for p in sorted(DATA_DIR.glob(f"{h}.*.csv")):
            name = p.name.split(".", 1)[1].removesuffix(".csv")
            if name != "benign" and name not in EXCLUDED_ATTACKS:
                attacks[name] = pd.read_csv(p, dtype="float32", nrows=N_ATK).to_numpy()
        splits = {"columns": columns, "train": train, "val": val, "test": test, "attacks": attacks}
        log.info("held-out %d: train %d rows from %s, test %d normal rows, %d attacks",
                 h, len(train), others, len(test), len(attacks))

        for det in a.detectors:
            runs = []
            for fname, cfg in GRID[det]:
                t0 = time.time()
                try:
                    r = run_one(det, cfg, fname, None, splits, a.seed)
                except Exception:
                    log.exception("FAILED held-out %d %s %s %s", h, det, fname, cfg)
                    continue
                r["held_out"], r["train_devices"] = h, others
                runs.append(r)
                log.info("held-out %d %-6s %-4s %-10s %6.1fKB fpr %.4f min_recall %.4f mean_recall %.4f "
                         "min_auc %.4f (%.0fs)", h, det, fname, r["label"], r["size_kb"], r["fpr"],
                         r["min_recall"], r["mean_recall"], r["min_auc"], time.time() - t0)
            (out_dir / f"{det}_heldout{h}.json").write_text(json.dumps(
                {"held_out": h, "detector": det, "train_cap": TRAIN_CAP, "val_cap": VAL_CAP,
                 "runs": runs}, indent=1))
    log.info("=== done in %.1f min", (time.time() - t_all) / 60)


if __name__ == "__main__":
    main()
