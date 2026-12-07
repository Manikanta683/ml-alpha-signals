"""The model: gradient-boosted regression on forward returns.

Why regression, not classification: a cross-sectional strategy ranks stocks
and buys the top few, so it needs a *continuous* score. A classifier throws
away magnitude (a +5% move and a +0.1% move both become "up") and, with
roughly balanced up/down days, spends most of its capacity re-learning the
base rate. Regression keeps the magnitude information the ranker uses.

HistGradientBoostingRegressor is the choice over random forests because it
handles the heavy-tailed, noisy return target better (squared-error loss on
winsorised targets, built-in early stopping, native NaN handling) and trains
fast enough to re-fit on every walk-forward fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance


def make_model(random_state: int = 42) -> HistGradientBoostingRegressor:
    """A regularised gradient-boosting regressor for noisy return targets."""
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=0.1,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=random_state,
    )


def winsorise(y: pd.Series, lower: float = 0.01, upper: float = 0.99) -> pd.Series:
    """Clip extreme forward returns — a few +20% earnings jumps would
    otherwise dominate the squared-error loss."""
    lo, hi = y.quantile(lower), y.quantile(upper)
    return y.clip(lo, hi)


def train_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: list[str],
    target: str = "fwd_ret",
) -> pd.Series:
    """Fit on ``train``, predict ``target`` for ``test`` rows.

    Returns a Series of predictions indexed like ``test``.
    """
    model = make_model()
    y_train = winsorise(train[target])
    model.fit(train[feature_cols], y_train)
    preds = model.predict(test[feature_cols])
    return pd.Series(preds, index=test.index, name="pred")


def permutation_feature_importance(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.Series:
    """Mean permutation importance (drop in R^2) per feature, sorted desc."""
    result = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=-1
    )
    return pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
