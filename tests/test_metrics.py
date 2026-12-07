"""Tests for evaluation metrics."""

import numpy as np
import pandas as pd

from ml_alpha import metrics


def _scored(pred: list[float], realised: list[float]) -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=len(pred))
    idx = pd.MultiIndex.from_product([dates, ["A", "B", "C"]], names=["date", "ticker"])
    return pd.DataFrame(
        {"pred": np.tile(pred, len(dates)), "fwd_ret": np.tile(realised, len(dates))},
        index=idx,
    )


def test_ic_is_one_for_perfect_ranking():
    df = _scored([0.03, 0.02, 0.01], [0.05, 0.02, -0.01])
    ic = metrics.daily_ic(df)
    assert (ic == 1.0).all()


def test_ic_is_minus_one_for_reversed_ranking():
    df = _scored([0.01, 0.02, 0.03], [0.05, 0.02, -0.01])
    ic = metrics.daily_ic(df)
    assert (ic == -1.0).all()


def test_sharpe_on_known_returns():
    # constant +1% per period, zero vol -> undefined; use a spread instead
    rets = pd.Series([0.02, 0.01, 0.02, 0.01, 0.02, 0.01])
    expected = rets.mean() / rets.std(ddof=1) * np.sqrt(252 / 5)
    assert metrics.sharpe_ratio(rets) == expected


def test_max_drawdown_on_known_equity():
    eq = pd.Series([1.0, 1.2, 0.9, 1.1])
    assert metrics.max_drawdown(eq) == -0.25  # 1.20 -> 0.90


def test_ic_summary_hit_rate():
    ic = pd.Series([0.2, -0.1, 0.3, 0.0, 0.1])
    s = metrics.ic_summary(ic)
    assert s["ic_hit_rate"] == 0.6
    assert s["n_days"] == 5
    assert s["mean_ic"] == 0.1
