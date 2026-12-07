"""Tests for purged, embargoed walk-forward validation."""

import pandas as pd

from ml_alpha import validate


def _dates(n: int = 1200) -> pd.DatetimeIndex:
    return pd.bdate_range("2021-01-04", periods=n)


def test_no_overlap_between_train_and_test():
    for train, test in validate.walk_forward_splits(_dates()):
        assert len(set(train) & set(test)) == 0
        assert train.max() < test.min(), "train must end before test starts"


def test_embargo_and_purge_gap():
    """Last train date is at least ~10 calendar days before the first test date."""
    for train, test in validate.walk_forward_splits(_dates()):
        gap = (test[0] - train[-1]).days
        assert gap >= 10, f"gap {gap} days is smaller than the purge window"


def test_expanding_window():
    folds = validate.walk_forward_splits(_dates())
    sizes = [len(train) for train, _ in folds]
    assert sizes == sorted(sizes), "training window must grow across folds"
    assert len(folds) >= 3


def test_split_frame_respects_dates():
    dates = _dates()
    folds = validate.walk_forward_splits(dates)
    train_dates, test_dates = folds[0]
    idx = pd.MultiIndex.from_product(
        [dates[:10], ["AAA", "BBB"]], names=["date", "ticker"]
    )
    df = pd.DataFrame({"fwd_ret": 0.01}, index=idx)
    train, test = validate.split_frame(df, train_dates, test_dates)
    # dates[:10] all precede the first test window, so they belong to train
    assert len(train) == 20
    assert len(test) == 0
