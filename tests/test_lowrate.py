"""Low-rate attack mixing (src/lowrate.py) on a tiny made-up feature layout."""

import numpy as np

from src.lowrate import _layout, mix

COLUMNS = ["H_L1_weight", "H_L1_mean", "H_L1_variance",
           "HH_L1_weight", "HH_L1_mean", "HH_L1_std"]
LAYOUT = _layout(COLUMNS)
BENIGN = np.array([[10.0, 100.0, 4.0, 5.0, 60.0, 1.0]])
ATTACK = np.array([[30.0, 500.0, 9.0, 8.0, 70.0, 2.0]])


def test_rate_zero_leaves_benign_traffic_unchanged():
    b, a = mix(BENIGN, ATTACK, 0.0, LAYOUT)
    assert np.allclose(b, BENIGN)
    assert a[0, 3] == 0  # attack's own pair stream has no weight at rate 0


def test_host_stats_merge_weights_and_means():
    b, a = mix(BENIGN, ATTACK, 0.5, LAYOUT)
    w = 10 + 0.5 * 30
    assert np.isclose(b[0, 0], w)
    assert np.isclose(b[0, 1], (10 * 100 + 15 * 500) / w)
    assert np.allclose(b[0, :3], a[0, :3])  # both directions see the same host totals


def test_variance_stays_non_negative():
    rng = np.random.default_rng(0)
    for r in [1.0, 0.1, 1e-3, 1e-5]:
        b, _ = mix(BENIGN, ATTACK * rng.uniform(0.5, 2, ATTACK.shape), r, LAYOUT)
        assert b[0, 2] >= 0
