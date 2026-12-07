"""Size sweep: how small can each detector get before it stops working?

For every size setting and feature set, train one detector on one device and
record accuracy, model size and per-row speed.

Run from the repo's main folder (defaults: devices 1 2 3, detectors ae pca kmeans ocsvm):
    python -m src.benchmark
    python -m src.benchmark --devices 1 2 3 4 5 6 7 8 9 --skip-existing
    python -m src.benchmark --devices 1 --detectors pca kmeans

What gets run per device and detector (one-factor-at-a-time, to keep run counts low):
    1. every size in GRID, using all 115 features
    2. every feature set in FEATURE_SETS, at ONE fixed size (FEATURE_CFG)
  Add --cross to run every size with every feature set instead (about 4x more runs).

Writes results/benchmark/{detector}_device{N}.json and a log to results/benchmark/benchmark.log
(the log is also printed to the console).

Notes
- Isolation forest is not run by default: it misses mirai.scan on most devices in the
  baseline results, and it has no numpy scorer for the Pi. Name it with --detectors to run it.
- Each attack is capped at its first N_ATK rows (contiguous, so the alert
  metrics still see rows in time order). Numbers can differ slightly from
  evaluate.py, which scores every row.
- size_kb counts the numbers a device must store at float32, plus the scaling
  constants. It excludes code and working memory (measure those on the device).
- latency_ms is a numpy single-row time on THIS computer. Use it to compare
  models with each other, not as a Pi or ESP32 number.
"""

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src import autoencoder
from src.alerting import alerts
from src.data import load_device, split_benign
from src.evaluate import DETECTORS, THRESHOLD_PCT

N_ATK = 50_000      # attack rows scored per attack file
ALERT_W = 25        # window for the majority-vote alert metrics
STRICT_PCT = 99.9   # a stricter alarm line, so scores that saturate at 1.0 still separate
PARITY_ROWS = 200   # normal rows (half this many) plus 20 rows per attack, for the parity check
LATENCY_ROWS = 2000


# ---- feature sets: fewer features = less to calculate live on the device ----
def _decay(c):
    return c.split("_L")[1].split("_")[0]


def _group(c):
    return c.split("_L")[0]


FEATURE_SETS = {
    "all": lambda c: True,                               # 115
    "w3": lambda c: _decay(c) in {"5", "1", "0.01"},     # 3 of 5 time windows
    "w2": lambda c: _decay(c) in {"5", "0.01"},          # 2 time windows
    "w1": lambda c: _decay(c) == "1",                    # 1 time window
    "no_HpHp": lambda c: _group(c) != "HpHp",            # drop host+port pair stats
    "MI_H": lambda c: _group(c) in {"MI_dir", "H"},      # only per-host stats
}

# ---- size settings, biggest (the repo's default) first ----
GRID = {
    "ae": [{"hidden": h} for h in ([86, 57, 38, 28], [28], [16], [8], [4], [2])],
    "pca": [{"k": k} for k in (28, 16, 8, 4, 2)],
    "kmeans": [{"k": k} for k in (16, 8, 4, 2, 1)],
    "ocsvm": [{"k": k} for k in (300, 100, 50, 20)],
    "iforest": [{"trees": t} for t in (100, 50, 20, 10, 5)],
}


# The one size used when comparing feature sets. Mid-sized on purpose: small enough to
# be cheap, big enough that fewer features (not a tiny model) explains any drop.
FEATURE_CFG = {
    "ae": {"hidden": [8]}, "pca": {"k": 8}, "kmeans": {"k": 4},
    "ocsvm": {"k": 50}, "iforest": {"trees": 50},
}
DEFAULT_DETECTORS = ["ae", "pca", "kmeans", "ocsvm"]

log = logging.getLogger("benchmark")


def label(detector, cfg):
    if detector == "ae":
        return "ae[" + "-".join(map(str, cfg["hidden"])) + "]"
    return f"{detector}[{next(iter(cfg.values()))}]"


def _too_big(detector, cfg, d):
    """Skip settings whose squeeze is not smaller than the input."""
    if detector == "ae":
        return cfg["hidden"][-1] >= d
    if detector == "pca":
        return cfg["k"] >= d
    return False


# ---- detectors. Each returns (native_score, fast_row_score, n_bytes, params) ----
# params = the saved numbers a device needs (None for iforest); used by scripts/export_to_pi.py
# native_score(x_scaled_batch) -> scores, higher = more anomalous (library code)
# fast_row_score(x_scaled_row) -> one score, plain numpy (what a device would run)
def build(detector, cfg, xtr, seed):
    d = xtr.shape[1]
    if detector == "ae":
        torch.manual_seed(seed)
        dims = [d] + cfg["hidden"]
        model = nn.Sequential(autoencoder._stack(dims), nn.Tanh(),
                              autoencoder._stack(dims[::-1]))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        data = torch.from_numpy(xtr)
        for _ in range(20):  # same epochs, batch size and learning rate as src/autoencoder.py
            for idx in torch.randperm(len(data)).split(256):
                xb = data[idx]
                loss = nn.functional.mse_loss(model(xb), xb)
                opt.zero_grad()
                loss.backward()
                opt.step()
        layers = [(m.weight.detach().numpy(), m.bias.detach().numpy())
                  for m in model.modules() if isinstance(m, nn.Linear)]

        @torch.no_grad()
        def native(x):
            xb = torch.from_numpy(x)
            return ((model(xb) - xb) ** 2).mean(1).numpy()

        def fast(x):
            y = x
            for i, (w, b) in enumerate(layers):
                y = w @ y + b
                if i < len(layers) - 1:
                    y = np.tanh(y)
            return float(np.mean((y - x) ** 2))

        params = {f"{n}{i}": a for i, (w, b) in enumerate(layers) for n, a in (("w", w), ("b", b))}
        return native, fast, sum(w.size + b.size for w, b in layers) * 4, params

    if detector == "pca":
        m = PCA(n_components=cfg["k"], random_state=seed).fit(xtr)
        c, mu = m.components_.astype(np.float32), m.mean_.astype(np.float32)
        native = lambda x: ((x - m.inverse_transform(m.transform(x))) ** 2).mean(1)

        def fast(x):
            r = c.T @ (c @ (x - mu)) + mu
            return float(np.mean((x - r) ** 2))

        return native, fast, (c.size + mu.size) * 4, {"components": c, "center": mu}

    if detector == "kmeans":
        m = MiniBatchKMeans(n_clusters=cfg["k"], random_state=seed, n_init=3).fit(xtr)
        cen = m.cluster_centers_.astype(np.float32)
        native = lambda x: m.transform(x).min(1)
        fast = lambda x: float(np.sqrt(((cen - x) ** 2).sum(1)).min())
        return native, fast, cen.size * 4, {"centers": cen}

    if detector == "ocsvm":
        nys = Nystroem(n_components=cfg["k"], random_state=seed)
        svm = SGDOneClassSVM(nu=0.01, random_state=seed)
        pipe = make_pipeline(nys, svm).fit(xtr)
        comp = nys.components_.astype(np.float32)
        # The kernel map and the linear SVM are both linear after the kernel, so
        # fold them into ONE vector: score = v . kernel(x, comp) - offset.
        v = (svm.coef_.ravel() @ nys.normalization_.T).astype(np.float32)
        off = float(np.ravel(svm.offset_)[0])
        gamma = 1.0 / d
        native = lambda x: -pipe.decision_function(x)

        def fast(x):
            k = np.exp(-gamma * ((comp - x) ** 2).sum(1))
            return -float(v @ k - off)

        return native, fast, (comp.size + v.size + 1) * 4, {
            "ref": comp, "v": v, "off": np.float32(off), "gamma": np.float32(gamma)}

    if detector == "iforest":
        m = IsolationForest(n_estimators=cfg["trees"], random_state=seed, n_jobs=-1).fit(xtr)
        nodes = sum(t.tree_.node_count for t in m.estimators_)
        native = lambda x: -m.score_samples(x)
        return native, None, nodes * 8, None  # assumes about 8 bytes per tree node

    raise ValueError(f"unknown detector {detector!r}, expected one of {DETECTORS}")


def run_one(detector, cfg, fname, d_raw, splits, seed):
    """Train one (config, feature set) and measure everything."""
    cols = [i for i, c in enumerate(splits["columns"]) if FEATURE_SETS[fname](c)]
    train, val, test = (splits[k][:, cols] for k in ("train", "val", "test"))
    scaler = StandardScaler().fit(train)
    tx = lambda x: scaler.transform(x).astype(np.float32)
    mean, scale = scaler.mean_.astype(np.float32), scaler.scale_.astype(np.float32)

    native, fast, n_bytes, _ = build(detector, cfg, tx(train), seed)
    n_bytes += (mean.size + scale.size) * 4  # scaling constants

    val_s, test_s = native(tx(val)), native(tx(test))
    thr = np.percentile(val_s, THRESHOLD_PCT)
    thr_strict = np.percentile(val_s, STRICT_PCT)

    recall, recall_strict, auc, atk_flags = {}, {}, {}, {}
    for name, arr in splits["attacks"].items():
        s = native(tx(arr[:, cols]))
        recall[name] = float((s > thr).mean())
        recall_strict[name] = float((s > thr_strict).mean())
        auc[name] = float(roc_auc_score(np.r_[np.zeros(len(test_s)), np.ones(len(s))],
                                        np.r_[test_s, s]))
        atk_flags[name] = s > thr

    benign_alerts = alerts(test_s > thr, ALERT_W)
    episodes = int(np.sum(np.diff(benign_alerts.astype(int)) == 1) + benign_alerts[0])
    alert_det = [float(alerts(f, ALERT_W).mean()) for f in atk_flags.values()]

    out = {
        "detector": detector, "label": label(detector, cfg), "config": cfg,
        "features": fname, "n_features": len(cols), "seed": seed,
        "size_kb": n_bytes / 1000,
        "fpr": float((test_s > thr).mean()),
        "min_recall": min(recall.values()), "mean_recall": float(np.mean(list(recall.values()))),
        "min_recall_strict": min(recall_strict.values()),  # at ~0.1% false alarms
        "min_auc": min(auc.values()), "mean_auc": float(np.mean(list(auc.values()))),
        f"alert{ALERT_W}_false_per_10k": episodes / len(benign_alerts) * 1e4,
        f"alert{ALERT_W}_min_detection": min(alert_det),
        "recall": recall, "recall_strict": recall_strict, "auc": auc,
        "latency_ms_mean": None, "latency_ms_p99": None, "numpy_matches": None,
    }

    if fast is not None:
        # Parity check on normal AND attack rows: same inputs, library vs numpy.
        parts = [test[:PARITY_ROWS // 2]] + [a[:20, cols] for a in splits["attacks"].values()]
        rows = ((np.vstack(parts) - mean) / scale).astype(np.float32)
        ref = native(rows)
        got = np.array([fast(r) for r in rows])
        err = float(np.max(np.abs(got - ref)) / (np.ptp(ref) + 1e-12))
        agree = float(np.mean((got > thr) == (ref > thr)))
        out["numpy_max_rel_err"], out["numpy_flag_agreement"] = err, agree
        out["numpy_matches"] = bool(agree >= 0.99)  # same alert/no-alert decisions as the library
        raw = test[:LATENCY_ROWS].astype(np.float32)
        for r in raw[:50]:                      # warm-up
            fast((r - mean) / scale)
        t = []
        for r in raw:
            t0 = time.perf_counter()
            fast((r - mean) / scale)            # scaling is part of the cost
            t.append(time.perf_counter() - t0)
        out["latency_ms_mean"] = float(np.mean(t) * 1000)
        out["latency_ms_p99"] = float(np.percentile(t, 99) * 1000)
    return out


def jobs(detector, feature_sets, cross):
    """(feature set, size config) pairs to run for one detector."""
    if cross:
        return [(f, cfg) for f in feature_sets for cfg in GRID[detector]]
    return ([("all", cfg) for cfg in GRID[detector]]
            + [(f, FEATURE_CFG[detector]) for f in feature_sets if f != "all"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--devices", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--detectors", nargs="+", choices=DETECTORS, default=DEFAULT_DETECTORS)
    ap.add_argument("--features", default=",".join(f for f in FEATURE_SETS if f != "all"),
                    help="feature sets to compare against 'all' (default: every other set)")
    ap.add_argument("--cross", action="store_true", help="run every size with every feature set")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a device/detector whose result file is already complete")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    out_dir = Path("results/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "benchmark.log")])
    log.info("=== start: %s", vars(a))

    feature_sets = ["all"] + [f for f in a.features.split(",") if f and f != "all"]
    total_t0 = time.time()
    for device in a.devices:
        todo = [d for d in a.detectors
                if not (a.skip_existing and (out_dir / f"{d}_device{device}.json").exists()
                        and json.loads((out_dir / f"{d}_device{device}.json").read_text()).get("complete"))]
        if not todo:
            log.info("device %d: nothing to do", device)
            continue
        t0 = time.time()
        benign, attacks = load_device(device)  # loaded once, shared by every detector
        train, val, test = split_benign(benign)
        splits = {
            "columns": list(benign.columns),
            "train": train.to_numpy(), "val": val.to_numpy(), "test": test.to_numpy(),
            "attacks": {k: v.iloc[:N_ATK].to_numpy() for k, v in attacks.items()},
        }
        del benign, attacks
        log.info("device %d: data loaded in %.0fs (%d attacks)", device, time.time() - t0, len(splits["attacks"]))

        for detector in todo:
            out_path = out_dir / f"{detector}_device{device}.json"
            plan = [(f, c) for f, c in jobs(detector, feature_sets, a.cross)
                    if not _too_big(detector, c, sum(FEATURE_SETS[f](x) for x in splits["columns"]))]
            runs = []
            save = lambda done: out_path.write_text(json.dumps(
                {"device": device, "detector": detector, "threshold_pct": THRESHOLD_PCT,
                 "complete": done, "runs": runs}, indent=1))
            for i, (fname, cfg) in enumerate(plan, 1):
                t1 = time.time()
                try:
                    r = run_one(detector, cfg, fname, None, splits, a.seed)
                except Exception:
                    log.exception("FAILED device %d %s %s %s", device, detector, fname, cfg)
                    continue
                runs.append(r)
                save(False)
                lat = "n/a" if r["latency_ms_mean"] is None else f"{r['latency_ms_mean']:.3f}ms"
                log.info("dev %d %-7s [%d/%d] %-8s %-20s %7.1fKB fpr %.4f min_recall %.4f "
                         "min_auc %.4f %s (%.0fs)", device, detector, i, len(plan), fname, r["label"],
                         r["size_kb"], r["fpr"], r["min_recall"], r["min_auc"], lat, time.time() - t1)
            save(True)
            log.info("saved %s (%d runs)", out_path, len(runs))
    log.info("=== done in %.1f min", (time.time() - total_t0) / 60)


if __name__ == "__main__":
    main()
