# ML Alpha Signals — Predicting 5-Day Forward Returns on NSE Large Caps

A cross-sectional machine-learning pipeline that predicts 5-day forward
returns for 11 liquid NSE large caps, and backtests the signals against a
plain momentum rule and NIFTY buy-and-hold.

**Headline result (out of sample, Mar 2024 – Sep 2026): the model has no
edge on this universe and horizon.** Mean daily IC −0.014 (t = −1.09),
and the ML strategy loses −24.6% while NIFTY is flat. That is the finding,
not a bug — see [Results](#results) and [Why it doesn't work (yet)](#why-it-doesnt-work-yet).

## What it does

1. **Data** — 5 years of daily OHLCV for 11 NSE large caps + NIFTY, via
   yfinance, cached under `data/` (re-downloaded automatically if missing).
2. **Features** — momentum (5/10/20/60-day returns), mean reversion
   (distance from 20-day SMA, RSI-14, Bollinger %B), volatility (20-day
   realised vol, ATR-14), volume ratio, market-relative momentum, and the
   cross-sectional rank of every feature on each date.
3. **Model** — `HistGradientBoostingRegressor` predicting the 5-day forward
   return. Regression, not classification: the strategy ranks stocks and
   buys the top few, so it needs a continuous score — a classifier throws
   away the magnitude information the ranker uses.
4. **Validation** — purged, embargoed walk-forward: expanding training
   window, 6-month test windows, a 5-day embargo gap, and purging of
   training rows whose 5-day label window overlaps the test window
   (Lopez de Prado's scheme). No random KFold on time series, ever.
5. **Backtest** — top 3 by predicted return, equal weight, 5-day holds,
   10 bps one-way costs charged on **turnover only** (a stock kept from
   last period costs nothing).

## Results

Out-of-sample, 5 walk-forward folds, 630 test days (12 Mar 2024 – 1 Oct 2026):

| | Mean IC | IC t-stat | IC hit rate |
|---|---|---|---|
| Model predictions vs realised 5-day returns | −0.014 | −1.09 | 47.3% |

Backtest, 126 five-day periods (12 Mar 2024 – 25 Sep 2026), 10 bps costs:

| Strategy | Total | CAGR | Sharpe | Max DD | Win rate |
|---|---|---|---|---|---|
| ML alpha (top 3) | −24.6% | −9.4% | −0.63 | −23.6% | 44% |
| Momentum (top 3) | −15.2% | −6.1% | −0.32 | −30.6% | 48% |
| NIFTY buy-and-hold | +0.5% | +1.2% | +0.08 | −14.7% | 48% |

Pre-cost, the ML strategy is −12.0% and momentum −7.1% — so roughly half
the ML loss is turnover cost and half is negative selection. The model
underperforms even the naive momentum rule.

Top features by permutation importance (last fold, out of sample):
`atr_14`, `vol_20`, `ret_20`, `ret_10`, `rsi14_rank` — volatility and
medium-term momentum dominate; volume and cross-sectional ranks add little.

![Equity curve](results/equity_curve.png)
![Feature importance](results/feature_importance.png)

## Why it doesn't work (yet)

- **No signal in the target.** A mean IC of −0.014 with |t| ≈ 1 is
  indistinguishable from zero. On 11 highly-analysed large caps, 5-day
  returns are close to unpredictable from price/volume features alone.
- **One fold was positive** (Sep 2025 – Mar 2026: IC +0.039, t = +1.34)
  and four were negative — the edge, if any, is regime-dependent, not
  stable.
- **Weekly rotation is expensive.** Even with turnover-aware costing,
  rebalancing a concentrated top-3 book every 5 days costs ~12 points
  over 2.5 years at 10 bps.
- **Concentration.** Top 3 of 11 names means single-stock risk dominates;
  one bad pick costs ~11% of the book for the week.
- **What could help:** a wider universe (NIFTY 50 instead of 11 names),
  longer horizons, fundamental/alternative features, or a longer-short
  construction. None of those were tried here — the point of this repo is
  the honest baseline, not a tuned result.

## Leakage discipline

- Every feature for date `t` uses closes/volumes through `t` only. Test:
  `test_no_look_ahead` spikes the last day's price and asserts all earlier
  features are unchanged.
- Labels are 5-day *forward* returns, so a (features, label) pair is a
  genuine prediction problem.
- Walk-forward folds purge training rows whose label window overlaps the
  test window and leave a 5-day embargo gap. Test:
  `test_embargo_and_purge_gap`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python examples/run_ml_alpha.py   # downloads data on first run
pytest tests/ -q                  # 18 tests
```

## Limitations (read before reusing)

- Signals are formed at the close and executed at the same close; live
  trading would face next-open execution and wider slippage than the
  10 bps assumed here.
- 11 large caps, 5 years, one market regime set — results do not generalise
  to small caps, other markets, or other horizons.
- No dividends, no taxes, no borrow costs (long-only, so no borrow).
- Survivorship: the universe is today's large caps; delisted names are
  absent by construction.

## Project layout

```
src/ml_alpha/
  data.py       yfinance download + cached panel loading
  features.py   point-in-time features + cross-sectional ranks
  labels.py     5-day forward returns
  model.py      HistGradientBoostingRegressor + winsorisation
  validate.py   purged, embargoed walk-forward splits
  backtest.py   top-N portfolio construction, turnover-aware costs
  metrics.py    IC, Sharpe, max drawdown, CAGR
  plots.py      equity curves, feature importance
examples/run_ml_alpha.py   full pipeline
tests/                     18 tests, incl. no-look-ahead + purge tests
results/                   equity_curve.png, feature_importance.png
```
