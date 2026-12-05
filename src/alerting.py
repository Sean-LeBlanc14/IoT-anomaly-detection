"""Majority-vote alerting over consecutive rows."""

import json
import sys
from pathlib import Path

import numpy as np

from src.evaluate import build_detector

WINDOWS = [1, 5, 10, 25, 50, 100]


def alerts(flags: np.ndarray, w: int) -> np.ndarray:
    """alert[i] = more than half of flags[i-w+1 .. i] are set; undefined before w rows."""
    counts = np.convolve(flags.astype(int), np.ones(w, dtype=int), mode="valid")
    return counts > w / 2


def evaluate(device: int, detector: str, seed: int = 0) -> dict:
    score, threshold, test, attacks = build_detector(device, detector, seed)
    benign_flags = score(test) > threshold
    attack_flags = {name: score(df) > threshold for name, df in attacks.items()}
    out = {}
    for w in WINDOWS:
        res = {"alert_fpr": float(alerts(benign_flags, w).mean())}
        a = alerts(benign_flags, w)
        episodes = int(np.sum(np.diff(a.astype(int)) == 1) + a[0])
        res["false_alerts_per_10k"] = episodes / len(benign_flags) * 1e4
        for name, flags in attack_flags.items():
            a = alerts(flags, w)
            first = int(np.argmax(a)) + w if a.any() else None  # rows until first alert
            res[name] = {"detection": float(a.mean()), "delay_rows": first}
        out[str(w)] = res
    return out


if __name__ == "__main__":
    device, detector = int(sys.argv[1]), sys.argv[2]
    res = evaluate(device, detector)
    out = Path("results/alerting") / f"{detector}_device{device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"device": device, "detector": detector, "windows": WINDOWS, "results": res}, indent=2))
    for w, r in res.items():
        dets = [v["detection"] for k, v in r.items() if isinstance(v, dict)]
        delays = [v["delay_rows"] for k, v in r.items() if isinstance(v, dict) and v["delay_rows"] is not None]
        print(f"W={w:>4}  alert_fpr {r['alert_fpr']:.4f}  false_alerts/10k {r['false_alerts_per_10k']:.2f}  min_detection {min(dets):.3f}  max_delay {max(delays) if delays else None}")
    print(f"saved {out}")