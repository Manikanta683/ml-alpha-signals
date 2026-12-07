"""ML alpha signals: predict 5-day forward returns from price/volume features.

A cross-sectional gradient-boosting model trained with purged, embargoed
walk-forward validation. Signals are formed at the close, held 5 trading
days, and compared against buy-and-hold NIFTY and a plain momentum rule.
"""

__all__ = [
    "data",
    "features",
    "labels",
    "model",
    "validate",
    "backtest",
    "metrics",
    "plots",
]

__version__ = "1.0.0"
