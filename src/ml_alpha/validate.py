"""Purged, embargoed walk-forward validation for time series.

Random KFold is invalid on time series: it trains on the future and tests
on the past, and with overlapping 5-day labels a train row can *contain*
the test row's outcome. This splitter (after Lopez de Prado's
"Advances in Financial Machine Learning") does three things:

1. **Expanding window** — each fold trains on everything before the test
   window, never after it.
2. **Purge** — training rows whose 5-day label window overlaps the start of
   the test window are dropped (their labels leak test-period information).
3. **Embargo** — a gap of ``embargo`` trading days is left between the last
   training date and the first test date, so no label interval straddles
   the train/test boundary.

The result is an out-of-sample prediction for every test row, produced by a
model that never saw that row's future.
"""

from __future__ import annotations

import pandas as pd

HORIZON = 5


def walk_forward_splits(
    dates: pd.DatetimeIndex,
    initial_train_days: int = 500,
    test_days: int = 126,
    embargo_days: int = HORIZON,
    horizon: int = HORIZON,
) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Yield (train_dates, test_dates) folds over the sorted unique dates.

    ``initial_train_days`` is the size of the first training window
    (in trading days); each fold then extends the training window to just
    before the test window and steps the test window forward by
    ``test_days``.
    """
    dates = pd.DatetimeIndex(sorted(set(dates)))
    folds: list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]] = []
    start = initial_train_days
    while start + test_days <= len(dates):
        test = dates[start : start + test_days]
        # purge: drop train rows whose label window reaches into the test
        # window (their labels overlap test-period prices)
        train_end = start - embargo_days
        train = dates[:train_end]
        train = train[train < test[0] - pd.Timedelta(days=horizon * 2)]
        folds.append((train, test))
        start += test_days
    return folds


def split_frame(
    df: pd.DataFrame,
    train_dates: pd.DatetimeIndex,
    test_dates: pd.DatetimeIndex,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a (date, ticker) panel by date membership."""
    idx_dates = df.index.get_level_values("date")
    train = df[idx_dates.isin(train_dates)]
    test = df[idx_dates.isin(test_dates)]
    return train, test
