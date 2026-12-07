"""Data loading: cached yfinance daily bars for NSE stocks + NIFTY index.

The example script downloads the universe once (``download_universe``) and
caches CSVs under ``data/``. Everything downstream reads the cache, so runs
are reproducible offline. Tickers that fail to download are skipped with a
warning rather than aborting the run.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pandas as pd

UNIVERSE = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "TCS.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "HINDUNILVR.NS",
    "LT.NS",
    "BAJFINANCE.NS",
    "KOTAKBANK.NS",
    "MARUTI.NS",
]

INDEX_TICKER = "^NSEI"

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def _flat_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance's (field, ticker) MultiIndex columns to plain names."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    return df


def download_universe(data_dir: str | Path, period: str = "5y") -> dict[str, pd.DataFrame]:
    """Download daily bars for the universe + index into ``data_dir``.

    Returns {ticker: dataframe}. Tickers with no data are skipped.
    """
    import yfinance as yf

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out: dict[str, pd.DataFrame] = {}
    for ticker in UNIVERSE + [INDEX_TICKER]:
        try:
            df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
        except Exception as exc:  # network / API failure: skip, don't crash
            warnings.warn(f"{ticker}: download failed ({exc})", stacklevel=2)
            continue
        if len(df) == 0:
            warnings.warn(f"{ticker}: no data returned, skipped", stacklevel=2)
            continue
        df = _flat_columns(df)
        df = df[[c for c in COLUMNS if c in df.columns]]
        fname = ticker.replace("^", "").replace(".NS", "") + ".csv"
        df.to_csv(data_dir / fname)
        out[ticker] = df
    return out


def load_panel(data_dir: str | Path) -> pd.DataFrame:
    """Load cached CSVs into a long panel with a (date, ticker) MultiIndex.

    Columns: Open, High, Low, Close, Volume. Rows are sorted by date then
    ticker. Only the intersection of trading days across tickers is kept, so
    every cross-section is complete (no survivorship fiddling mid-sample).
    """
    data_dir = Path(data_dir)
    frames = []
    for ticker in UNIVERSE:
        fname = data_dir / (ticker.replace(".NS", "") + ".csv")
        if not fname.exists():
            continue
        df = pd.read_csv(fname, index_col=0, parse_dates=True)
        df = _flat_columns(df)
        df = df[[c for c in COLUMNS if c in df.columns]].copy()
        df["ticker"] = ticker
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No cached bars in {data_dir} — run download_universe() first")
    panel = pd.concat(frames)
    panel.index.name = "date"
    panel = panel.reset_index().set_index(["date", "ticker"]).sort_index()
    # keep only dates present for every ticker (complete cross-sections)
    counts = panel.groupby(level="date").size()
    full_dates = counts[counts == len(UNIVERSE)].index
    panel = panel.loc[panel.index.get_level_values("date").isin(full_dates)]
    return panel


def load_index(data_dir: str | Path) -> pd.Series:
    """Load the cached NIFTY index close series (for market features)."""
    fname = Path(data_dir) / "NSEI.csv"
    df = pd.read_csv(fname, index_col=0, parse_dates=True)
    df = _flat_columns(df)
    return df["Close"].rename("nifty_close")
