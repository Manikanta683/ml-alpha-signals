"""Charts: equity curves and feature importance."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(
    curves: dict[str, pd.Series],
    path: str,
    title: str = "ML alpha vs baselines — wealth index (rebased to 1.0)",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for name, curve in curves.items():
        ax.plot(curve.index, curve.values, label=name, linewidth=1.5)
    ax.set_title(title)
    ax.set_ylabel("Wealth index")
    ax.set_xlabel("Date")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_importance(importance: pd.Series, path: str, top_n: int = 15) -> None:
    top = importance.head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top.index, top.values)
    ax.set_title(f"Permutation importance — top {top_n} features (drop in R²)")
    ax.set_xlabel("Mean importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
