"""Load N-BaIoT per device and split benign traffic for one-class training."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "nbaiot"
DEVICES = range(1, 10)
EXCLUDED_ATTACKS = {"gafgyt.tcp", "gafgyt.udp"}


def load_device(device: int) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return (benign, attacks) where attacks maps e.g. 'mirai.syn' to its frame"""
    benign = pd.read_csv(DATA_DIR / f"{device}.benign.csv", dtype="float32")
    attacks = {}
    for p in sorted(DATA_DIR.glob(f"{device}.*.csv")):
        name = p.name.split(".", 1)[1].removesuffix(".csv")
        if name == "benign" or name in EXCLUDED_ATTACKS:
            continue
        attacks[name] = pd.read_csv(p, dtype="float32")
    return benign, attacks


def split_benign(benign: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train, threshold-validation, and test sets"""
    n = len(benign)
    a, b = n // 3, 2 * n // 3
    return benign.iloc[:a], benign.iloc[a:b], benign.iloc[b:]