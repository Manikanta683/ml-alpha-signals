"""Evaluation metrics: information coefficient, hit rate, risk-adjusted returns.

IC (information coefficient) is the per-day Spearman rank correlation
between predicted and realised forward returns, averaged across days.
A daily IC near zero means the model has no cross-sectional edge that day;
the mean IC and its t-statistic say whether the edge is real or noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def daily_ic(
    scored: pd.DataFrame,
    pred_col: str = "pred",
    target_col: str = "fwd_ret",
) -> pd.Series:
    """Per-day Spearman IC between predictions and realised forward returns."""
    def _ic(day: pd.DataFrame) -> float:
        if len(day) < 3:
            return np.nan
        return stats.spearmanr(day[pred_col], day[target_col]).statistic

    return scored.groupby(level="date").apply(_ic).rename("ic")


def ic_summary(ic: pd.Series) -> dict[str, float]:
    """Mean IC, its t-statistic, and the fraction of days with IC > 0."""
    ic = ic.dropna()
    mean_ic = float(ic.mean())
    t_stat = float(mean_ic / (ic.std(ddof=1) / np.sqrt(len(ic)))) if len(ic) > 1 else float("nan")
    return {
        "mean_ic": mean_ic,
        "ic_t_stat": t_stat,
        "ic_hit_rate": float((ic > 0).mean()),
        "n_days": int(len(ic)),
    }


def sharpe_ratio(returns: pd.Series, periods_per_year: float = 252 / 5) -> float:
    """Annualised Sharpe on 5-day period returns (risk-free rate assumed 0)."""
    r = returns.dropna()
    if r.std(ddof=1) == 0 or len(r) < 2:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Maximum peak-to-trough drawdown as a fraction (e.g. -0.12 = -12%)."""
    running_max = equity.cummax()
    dd = equity / running_max - 1
    return float(dd.min())


def cagr(equity: pd.Series, n_periods: int, periods_per_year: float = 252 / 5) -> float:
    """Compound annual growth rate from a wealth index."""
    if len(equity) < 2 or equity.iloc[0] <= 0:
        return float("nan")
    years = n_periods / periods_per_year
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def strategy_summary(period_rets: pd.Series) -> dict[str, float]:
    """One-line summary of a strategy's period returns."""
    eq = (1 + period_rets).cumprod()
    return {
        "total_return": float(eq.iloc[-1] - 1),
        "cagr": cagr(eq, len(period_rets)),
        "sharpe": sharpe_ratio(period_rets),
        "max_drawdown": max_drawdown(eq),
        "n_periods": int(len(period_rets)),
        "win_rate": float((period_rets > 0).mean()),
    }
