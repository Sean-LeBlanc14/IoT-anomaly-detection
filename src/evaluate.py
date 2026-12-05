"""Fit a one-class detector per device, threshold on benign validation, score test."""

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import autoencoder
from src.data import load_device, split_benign

# Threshold at this percentile
THRESHOLD_PCT = 99.0

DETECTORS = ["iforest", "ae", "pca", "ocsvm", "kmeans"]


def build_detector(device: int, detector: str, seed: int = 0,
                   poison_attack: str | None = None, poison_frac: float = 0.0):
    benign, attacks = load_device(device)
    train, val, test = split_benign(benign)

    if poison_frac > 0:
        rng = np.random.default_rng(seed)
        n = int(poison_frac * len(train))
        src = attacks[poison_attack]
        picked = rng.choice(len(src), size=n, replace=False)
        train = train.copy()
        train.iloc[rng.choice(len(train), size=n, replace=False)] = src.iloc[picked].to_numpy()
        # Drop the injected rows from evaluation so recall isn't measured on rows
        # the model trained on.
        attacks = {**attacks, poison_attack: src.drop(src.index[picked])}

    scaler = StandardScaler().fit(train.to_numpy())
    tx = lambda x: scaler.transform(np.asarray(x)).astype(np.float32)

    # Every score is oriented so higher = more anomalous
    if detector == "iforest":
        model = IsolationForest(random_state=seed, n_jobs=-1).fit(tx(train))
        score = lambda x: -model.score_samples(tx(x))
    elif detector == "ae":
        model = autoencoder.fit(tx(train), seed=seed)
        score = lambda x: autoencoder.score(model, tx(x))
    elif detector == "pca":
        # 28 components matches the AE bottleneck, so this is its linear counterpart.
        model = PCA(n_components=28, random_state=seed).fit(tx(train))
        def score(x):
            z = tx(x)
            return ((z - model.inverse_transform(model.transform(z))) ** 2).mean(1)
    elif detector == "ocsvm":
        model = make_pipeline(
            Nystroem(n_components=300, random_state=seed),
            SGDOneClassSVM(nu=0.01, random_state=seed),
        ).fit(tx(train))
        score = lambda x: -model.decision_function(tx(x))
    elif detector == "kmeans":
        # Distance to the nearest benign centroid
        model = MiniBatchKMeans(n_clusters=16, random_state=seed, n_init=3).fit(tx(train))
        score = lambda x: model.transform(tx(x)).min(1)
    else:
        raise ValueError(f"unknown detector {detector!r}, expected one of {DETECTORS}")

    threshold = np.percentile(score(val), THRESHOLD_PCT)
    return score, threshold, test, attacks


def run_device(device: int, detector: str = "iforest", seed: int = 0) -> dict:
    score, threshold, test, attacks = build_detector(device, detector, seed)
    results = {"fpr": float((score(test) > threshold).mean())}
    for name, df in attacks.items():
        results[name] = float((score(df) > threshold).mean())  # recall
    return results


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    device, detector = int(sys.argv[1]), sys.argv[2]
    results = run_device(device, detector)

    out = Path("results") / f"{detector}_device{device}.json"
    out.parent.mkdir(exist_ok=True)
    # Store the settings with the numbers so a result file is self-describing
    # after THRESHOLD_PCT or the seed change.
    out.write_text(json.dumps(
        {"device": device, "detector": detector, "threshold_pct": THRESHOLD_PCT,
         "seed": 0, "results": results},
        indent=2,
    ))

    for k, v in results.items():
        print(f"{k:16s} {v:.4f}")
    print(f"saved {out}")