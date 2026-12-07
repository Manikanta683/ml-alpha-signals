"""Tests for feature engineering, including the leakage discipline."""

import numpy as np
import pandas as pd
import pytest

from ml_alpha import features


def _tiny_panel(n_days: int = 80, tickers=("AAA", "BBB")) -> pd.DataFrame:
    """Synthetic panel with deterministic prices (no network)."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    frames = []
    for i, t in enumerate(tickers):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n_days)) + i * 0.01)
        df = pd.DataFrame(
            {
                "Open": close * 0.999,
                "High": close * 1.005,
                "Low": close * 0.995,
                "Close": close,
                "Volume": rng.integers(1_000_000, 2_000_000, n_days),
            },
            index=dates,
        )
        df["ticker"] = t
        frames.append(df)
    panel = pd.concat(frames)
    panel.index.name = "date"
    return panel.reset_index().set_index(["date", "ticker"]).sort_index()


def _nifty(n_days: int = 80) -> pd.Series:
    rng = np.random.default_rng(11)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, n_days)))
    return pd.Series(close, index=pd.bdate_range("2023-01-02", periods=n_days), name="nifty_close")


def test_no_look_ahead():
    """Changing a FUTURE price must not change features at earlier dates."""
    panel = _tiny_panel()
    nifty = _nifty()
    base = features.build_features(panel, nifty)

    # spike the last day's close for AAA by +50% — this is "the future"
    # relative to every earlier date
    panel2 = panel.copy()
    last_date = panel2.index.get_level_values("date").max()
    idx = (last_date, "AAA")
    panel2.loc[idx, "Close"] *= 1.5
    panel2.loc[idx, "High"] *= 1.5
    changed = features.build_features(panel2, nifty)

    earlier = base.index.get_level_values("date") < last_date
    pd.testing.assert_frame_equal(base[earlier], changed[earlier])


def test_ret_5_matches_manual_computation():
    panel = _tiny_panel()
    feats = features.build_features(panel, _nifty())
    close = panel["Close"]
    # pick a row well inside the frame (warm-up rows are dropped)
    date, ticker = feats.index[10]
    shifted = close.groupby(level="ticker").shift(5)
    expected = close.loc[(date, ticker)] / shifted.loc[(date, ticker)] - 1
    assert feats.loc[(date, ticker), "ret_5"] == pytest.approx(expected)


def test_rsi_bounded():
    feats = features.build_features(_tiny_panel(), _nifty())
    assert feats["rsi14"].between(0, 100).all()


def test_rank_features_in_unit_interval():
    feats = features.build_features(_tiny_panel(), _nifty())
    rank_cols = [c for c in feats.columns if c.endswith("_rank")]
    assert rank_cols, "no rank features produced"
    assert ((feats[rank_cols] > 0) & (feats[rank_cols] <= 1)).all().all()


def test_feature_columns_complete():
    feats = features.build_features(_tiny_panel(), _nifty())
    assert set(features.ALL_FEATURES) == set(feats.columns)
    assert feats.isna().sum().sum() == 0, "NaNs leaked into the feature frame"
