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

# Threshold at this percentile of benign validation scores
THRESHOLD_PCT = 99.0

DETECTORS = ["iforest", "ae", "pca", "ocsvm", "kmeans"]


def run_device(device: int, detector: str = "iforest", seed: int = 0) -> dict:
    benign, attacks = load_device(device)
    train, val, test = split_benign(benign)

    scaler = StandardScaler().fit(train)
    # StandardScaler returns float64; the AE's weights are float32.
    tx = lambda df: scaler.transform(df).astype(np.float32)

    # Every score is oriented so higher = more anomalous
    if detector == "iforest":
        model = IsolationForest(random_state=seed, n_jobs=-1).fit(tx(train))
        score = lambda df: -model.score_samples(tx(df))
    elif detector == "ae":
        model = autoencoder.fit(tx(train), seed=seed)
        score = lambda df: autoencoder.score(model, tx(df))
    elif detector == "pca":
        # 28 components matches the AE bottleneck, so this is its linear counterpart.
        model = PCA(n_components=28, random_state=seed).fit(tx(train))
        def score(df):
            x = tx(df)
            return ((x - model.inverse_transform(model.transform(x))) ** 2).mean(1)
    elif detector == "ocsvm":
        model = make_pipeline(
            Nystroem(n_components=300, random_state=seed),
            SGDOneClassSVM(nu=0.01, random_state=seed),
        ).fit(tx(train))
        score = lambda df: -model.decision_function(tx(df))
    elif detector == "kmeans":
        # Distance to the nearest benign centroid
        model = MiniBatchKMeans(n_clusters=16, random_state=seed, n_init=3).fit(tx(train))
        score = lambda df: model.transform(tx(df)).min(1)
    else:
        raise ValueError(f"unknown detector {detector!r}, expected one of {DETECTORS}")

    threshold = np.percentile(score(val), THRESHOLD_PCT)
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