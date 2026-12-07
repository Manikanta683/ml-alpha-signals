"""Point-in-time feature engineering.

Every feature for date ``t`` is computed using closes/volumes through ``t``
only — never ``t+1`` or later. That is the whole leakage discipline: a
feature that peeks at tomorrow's price would make the backtest a fantasy.

Feature families (all per ticker, computed on the daily panel):
- momentum: past returns over 5/10/20/60 trading days
- mean reversion: distance from 20-day SMA, RSI(14), Bollinger %B
- volatility: 20-day realised volatility of log returns, ATR(14)
- volume: volume vs its 20-day average, turnover proxy
- market-relative: stock return minus NIFTY return over 5/20 days
- cross-sectional: each raw feature ranked across tickers on the same date
  (``*_rank``), which is what a cross-sectional model actually trades on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_60",
    "dist_sma20",
    "rsi14",
    "bollinger_pctb",
    "vol_20",
    "atr_14",
    "vol_ratio",
    "rel_ret_5",
    "rel_ret_20",
]

RANK_FEATURES = [f + "_rank" for f in FEATURES]

ALL_FEATURES = FEATURES + RANK_FEATURES


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI, computed from past closes only."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / window, adjust=False).mean()


def _per_ticker_features(group: pd.DataFrame) -> pd.DataFrame:
    """Features for one ticker; ``group`` is sorted by date, past data only."""
    close = group["Close"]
    high = group["High"]
    low = group["Low"]
    volume = group["Volume"]
    logret = np.log(close / close.shift(1))

    out = pd.DataFrame(index=group.index)
    out["ret_5"] = close / close.shift(5) - 1
    out["ret_10"] = close / close.shift(10) - 1
    out["ret_20"] = close / close.shift(20) - 1
    out["ret_60"] = close / close.shift(60) - 1
    sma20 = close.rolling(20).mean()
    out["dist_sma20"] = close / sma20 - 1
    out["rsi14"] = _rsi(close, 14)
    std20 = close.rolling(20).std()
    out["bollinger_pctb"] = (close - (sma20 - 2 * std20)) / (4 * std20)
    out["vol_20"] = logret.rolling(20).std() * np.sqrt(252)
    out["atr_14"] = _atr(high, low, close, 14) / close
    out["vol_ratio"] = volume / volume.rolling(20).mean()
    return out


def build_features(panel: pd.DataFrame, nifty_close: pd.Series) -> pd.DataFrame:
    """Build the full feature panel.

    Parameters
    ----------
    panel : DataFrame with (date, ticker) MultiIndex, OHLCV columns.
    nifty_close : Series of NIFTY closes indexed by date.

    Returns a DataFrame indexed (date, ticker) with one column per feature
    in ``ALL_FEATURES``. Rows with any NaN (warm-up) are dropped.
    """
    feats = panel.groupby(level="ticker", group_keys=False).apply(_per_ticker_features)
    # market-relative momentum (index aligned on date)
    nifty = nifty_close.reindex(panel.index.get_level_values("date").unique()).sort_index()
    nifty_ret5 = nifty / nifty.shift(5) - 1
    nifty_ret20 = nifty / nifty.shift(20) - 1
    dates = feats.index.get_level_values("date")
    feats["rel_ret_5"] = feats["ret_5"] - nifty_ret5.reindex(dates).to_numpy()
    feats["rel_ret_20"] = feats["ret_20"] - nifty_ret20.reindex(dates).to_numpy()
    # cross-sectional ranks, computed per date across tickers
    for col in FEATURES:
        feats[col + "_rank"] = feats.groupby(level="date")[col].rank(pct=True)
    return feats.dropna()
