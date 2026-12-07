"""Forward-return labels.

The label for date ``t`` is the 5-trading-day forward return,
``close[t+5] / close[t] - 1``. Features are built from data through ``t``
only, so a (features[t], label[t]) pair is a genuine prediction problem:
everything known at the close of ``t``, predicting the next 5 days.
"""

from __future__ import annotations

import pandas as pd

HORIZON = 5


def make_labels(panel: pd.DataFrame, horizon: int = HORIZON) -> pd.Series:
    """5-day forward returns, indexed (date, ticker), named ``fwd_ret``."""
    close = panel["Close"]
    fwd = close.groupby(level="ticker").shift(-horizon) / close - 1
    return fwd.rename("fwd_ret")


def align_features_labels(features: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Inner-join features and labels on (date, ticker), dropping NaNs."""
    df = features.join(labels, how="inner")
    return df.dropna()
