"""Time-ordered benign split (src/data.py)."""

import pandas as pd

from src.data import split_benign


def test_split_is_time_ordered_thirds_without_overlap():
    df = pd.DataFrame({"x": range(100)})
    train, val, test = split_benign(df)
    assert (len(train), len(val), len(test)) == (33, 33, 34)
    assert train.x.max() < val.x.min() and val.x.max() < test.x.min()
