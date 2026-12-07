"""End-to-end run: download data (if needed), build features, walk-forward
train a gradient-boosting model, and backtest its signals against baselines.

Run from the project root:
    python examples/run_ml_alpha.py

Prints the out-of-sample information coefficient, the ML strategy vs
momentum vs NIFTY buy-and-hold, and saves charts to results/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ml_alpha import backtest, data, features, labels, metrics, model, plots, validate

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
TOP_N = 3
COST_BPS = 10


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not any(DATA_DIR.glob("*.csv")):
        print("No cached data — downloading 5y of NSE bars via yfinance ...")
        data.download_universe(DATA_DIR)

    panel = data.load_panel(DATA_DIR)
    nifty = data.load_index(DATA_DIR)
    print(f"Panel: {len(panel)} rows, "
          f"{panel.index.get_level_values('date').nunique()} trading days, "
          f"{panel.index.get_level_values('ticker').nunique()} tickers")

    feats = features.build_features(panel, nifty)
    labs = labels.make_labels(panel)
    df = labels.align_features_labels(feats, labs)
    print(f"Model frame: {len(df)} rows after warm-up / label alignment")

    feature_cols = features.ALL_FEATURES
    dates = df.index.get_level_values("date").unique().sort_values()
    folds = validate.walk_forward_splits(dates)
    print(f"Walk-forward folds: {len(folds)} "
          f"(train from 500 days, test windows of 126 days, 5-day embargo)")

    oos_parts = []
    last_model = None
    last_test = None
    for i, (train_dates, test_dates) in enumerate(folds, 1):
        train, test = validate.split_frame(df, train_dates, test_dates)
        preds = model.train_predict(train, test, feature_cols)
        test = test.copy()
        test["pred"] = preds
        oos_parts.append(test)
        # keep the final fold's model for feature importance
        if i == len(folds):
            last_model = model.make_model()
            last_model.fit(train[feature_cols], model.winsorise(train["fwd_ret"]))
            last_test = test
        print(f"  fold {i}: train {len(train)} rows, test {len(test)} rows "
              f"({test_dates[0].date()} -> {test_dates[-1].date()})")

    oos = pd.concat(oos_parts).sort_index()

    # --- information coefficient (out of sample) ---
    ic = metrics.daily_ic(oos)
    ic_sum = metrics.ic_summary(ic)
    print("\nOut-of-sample information coefficient (daily Spearman IC):")
    print(f"  mean IC     : {ic_sum['mean_ic']:.4f}")
    print(f"  IC t-stat   : {ic_sum['ic_t_stat']:.2f}")
    print(f"  IC hit rate : {ic_sum['ic_hit_rate']:.1%} of days")
    print(f"  days        : {ic_sum['n_days']}")

    # --- backtests on the same out-of-sample dates ---
    ml_rets = backtest.build_period_returns(oos, score_col="pred", top_n=TOP_N, cost_bps=COST_BPS)
    mom = oos.copy()
    mom["pred"] = backtest.momentum_scores(oos)
    mom_rets = backtest.build_period_returns(mom, score_col="pred", top_n=TOP_N, cost_bps=COST_BPS)

    # NIFTY buy-and-hold over the same 5-day periods
    nifty_fwd = nifty.shift(-5) / nifty - 1
    nifty_rets = nifty_fwd.reindex(ml_rets.index).dropna()
    common = ml_rets.index.intersection(mom_rets.index).intersection(nifty_rets.index)
    ml_rets, mom_rets, nifty_rets = ml_rets.loc[common], mom_rets.loc[common], nifty_rets.loc[common]

    summaries = {
        "ML alpha (top 3)": metrics.strategy_summary(ml_rets),
        "Momentum (top 3)": metrics.strategy_summary(mom_rets),
        "NIFTY buy-and-hold": metrics.strategy_summary(nifty_rets),
    }
    print("\nBacktest (5-day holds, 10 bps one-way costs, "
          f"{len(common)} periods, {common[0].date()} -> {common[-1].date()}):")
    print(f"{'strategy':<22} {'total':>8} {'CAGR':>8} {'Sharpe':>7} {'max DD':>8} {'win%':>6}")
    for name, s in summaries.items():
        print(f"{name:<22} {s['total_return']:>7.1%} {s['cagr']:>7.1%} "
              f"{s['sharpe']:>7.2f} {s['max_drawdown']:>7.1%} {s['win_rate']:>5.0%}")

    curves = {
        "ML alpha (top 3)": backtest.equity_curve(ml_rets),
        "Momentum (top 3)": backtest.equity_curve(mom_rets),
        "NIFTY buy-and-hold": backtest.equity_curve(nifty_rets),
    }
    plots.plot_equity_curves(curves, str(RESULTS_DIR / "equity_curve.png"))

    # --- feature importance (permutation, last fold) ---
    importance = model.permutation_feature_importance(
        last_model, last_test[feature_cols], last_test["fwd_ret"], n_repeats=5
    )
    plots.plot_feature_importance(importance, str(RESULTS_DIR / "feature_importance.png"))
    print("\nTop 10 features by permutation importance (last fold, OOS):")
    for feat, imp in importance.head(10).items():
        print(f"  {feat:<20} {imp:.5f}")
    print("\nCharts saved to results/equity_curve.png and results/feature_importance.png")


if __name__ == "__main__":
    main()
