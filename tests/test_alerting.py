"""Majority-vote alerting (src/alerting.py)."""

import numpy as np

from src.alerting import alerts


def test_window_of_one_is_the_raw_flags():
    flags = np.array([0, 1, 1, 0, 1], dtype=bool)
    assert (alerts(flags, 1) == flags).all()


def test_isolated_spikes_never_alert():
    flags = np.zeros(100, dtype=bool)
    flags[[10, 40, 70]] = True  # one-off false positives
    assert not alerts(flags, 5).any()


def test_sustained_attack_alerts_after_a_majority():
    flags = np.r_[np.zeros(20), np.ones(20)].astype(bool)
    a = alerts(flags, 5)
    # alert[i] covers rows i..i+4; the first window with 3 of 5 flagged starts at row 18.
    assert not a[:18].any() and a[18:].all()


def test_exactly_half_is_not_a_majority():
    assert not alerts(np.array([1, 1, 0, 0], dtype=bool), 4).any()
