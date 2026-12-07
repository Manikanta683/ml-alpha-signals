"""Tests for portfolio construction and cost handling."""

import numpy as np
import pandas as pd

from ml_alpha import backtest


def _scored_frame() -> pd.DataFrame:
    """30 dates x 4 tickers with known predictions and forward returns."""
    dates = pd.bdate_range("2023-01-02", periods=30)
    tickers = ["A", "B", "C", "D"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(3)
    df = pd.DataFrame(index=idx)
    # predictions: A always best, then B, C, D — deterministic ranking
    df["pred"] = [ {"A": 0.03, "B": 0.02, "C": 0.01, "D": -0.01}[t] for _, t in idx]
    df["fwd_ret"] = rng.normal(0.005, 0.02, len(idx))
    return df


def test_top_n_selection_picks_highest_scores():
    scored = _scored_frame()
    rets = backtest.build_period_returns(scored, top_n=2, cost_bps=0)
    # every period should hold A and B: mean of their fwd_ret
    for d, r in rets.items():
        day = scored.xs(d, level="date")
        expected = day.loc[["A", "B"], "fwd_ret"].mean()
        assert r == expected


def test_costs_charged_on_turnover_only():
    """Same book every period: only the first period pays (establishing it)."""
    scored = _scored_frame()
    gross = backtest.build_period_returns(scored, top_n=2, cost_bps=0)
    net = backtest.build_period_returns(scored, top_n=2, cost_bps=100)  # 1% one-way
    # first period buys the book once (turnover 1.0); later periods hold the
    # same names, so turnover is 0 and no cost is paid
    expected = gross.copy()
    expected.iloc[0] -= 0.01
    pd.testing.assert_series_equal(net, expected, check_names=False)


def test_costs_on_full_flip():
    """Book flips entirely every period: each flip pays 2 x one-way cost."""
    dates = pd.bdate_range("2023-01-02", periods=30)
    tickers = ["A", "B", "C", "D"]
    idx = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    rng = np.random.default_rng(3)
    df = pd.DataFrame(index=idx)
    # alternate the top-2 by 5-day block: A/B, then C/D, then A/B ...
    preds = []
    for i, (d, t) in enumerate(idx):
        block = (i // len(tickers) // 5) % 2
        rank = {"A": 0.03, "B": 0.02, "C": 0.01, "D": -0.01} if block == 0 else \
               {"C": 0.03, "D": 0.02, "A": 0.01, "B": -0.01}
        preds.append(rank[t])
    df["pred"] = preds
    df["fwd_ret"] = rng.normal(0.005, 0.02, len(idx))
    gross = backtest.build_period_returns(df, top_n=2, cost_bps=0)
    net = backtest.build_period_returns(df, top_n=2, cost_bps=100)
    # first period: buy book (turnover 1.0 -> 1%); every later period flips
    # the whole book (turnover 2.0 -> 2%)
    expected = gross.copy()
    expected.iloc[0] -= 0.01
    expected.iloc[1:] -= 0.02
    pd.testing.assert_series_equal(net, expected, check_names=False)


def test_equity_curve_compounds():
    rets = pd.Series([0.10, -0.05, 0.02])
    eq = backtest.equity_curve(rets)
    assert eq.iloc[-1] == 1.10 * 0.95 * 1.02
    assert eq.iloc[0] == 1.10
