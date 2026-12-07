"""Backtest: turn predictions into a portfolio and measure it honestly.

Construction (same for the ML model and the momentum baseline, so the
comparison is apples-to-apples):
- Rebalance every 5 trading days (the prediction horizon).
- At each rebalance date, rank stocks by score and buy the top ``top_n``
  in equal weight. Hold 5 days, then rebalance.
- Signals are formed at the close and executed at the same close — a
  simplification noted in the README (live trading would face next-open
  execution and wider slippage).
- Costs are charged on TURNOVER, not on the whole book: at each rebalance,
  cost = ``cost_bps`` x the sum of absolute weight changes. A stock kept
  from last period costs nothing; only bought/sold notional pays. The first
  period pays the full one-way cost of establishing the book. (An earlier
  version charged a full round-trip every period, which overstated costs
  roughly 2-3x — see README.)

Baselines:
- ``buy_and_hold``: NIFTY index over the same dates (the market return).
- ``momentum_rule``: same top-``top_n`` / 5-day construction, but ranked by
  past 20-day return instead of the model's prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_COST_BPS = 10  # 10 bps one-way


def build_period_returns(
    scored: pd.DataFrame,
    score_col: str = "pred",
    top_n: int = 3,
    cost_bps: float = DEFAULT_COST_BPS,
) -> pd.Series:
    """Per-period portfolio returns from a scored (date, ticker) frame.

    ``scored`` must have the score column and a ``fwd_ret`` column (the
    realised 5-day forward return). Rebalance dates are every 5th date in
    the frame; at each, the top ``top_n`` stocks by score are bought equal
    weight and held 5 days. Returns are net of turnover-aware costs.
    """
    dates = scored.index.get_level_values("date").unique().sort_values()
    # rebalance on every 5th date, aligned to the frame start
    rebalance_dates = dates[::5]
    period_rets: dict[pd.Timestamp, float] = {}
    prev_weights: dict[str, float] = {}
    for d in rebalance_dates:
        day = scored.xs(d, level="date")
        if len(day) < top_n:
            continue
        picks = day.nlargest(top_n, score_col)
        tickers = list(picks.index.get_level_values("ticker"))
        weights = {t: 1.0 / top_n for t in tickers}
        # turnover = sum of absolute weight changes vs the previous book
        all_tickers = set(weights) | set(prev_weights)
        turnover = sum(abs(weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
        cost = (cost_bps / 10_000) * turnover
        gross = picks["fwd_ret"].mean()
        period_rets[d] = gross - cost
        prev_weights = weights
    return pd.Series(period_rets, name="period_ret").sort_index()


def equity_curve(period_rets: pd.Series) -> pd.Series:
    """Cumulative wealth index starting at 1.0."""
    return (1 + period_rets).cumprod()


def buy_and_hold_index(nifty_close: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """NIFTY total-return proxy over [start, end], rebased to 1.0."""
    s = nifty_close.loc[start:end]
    return (s / s.iloc[0]).rename("nifty")


def momentum_scores(df: pd.DataFrame) -> pd.Series:
    """Baseline score: past 20-day return (the feature ``ret_20``)."""
    return df["ret_20"].rename("pred")
