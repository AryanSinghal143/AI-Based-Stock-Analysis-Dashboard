"""Feature engineering for next-day price prediction.

Every feature on date t is computed only from prices up to and including t,
and the target is the return from t to t+1. This guarantees the model never
sees the future when it makes a prediction.

Features and target are expressed as *returns / ratios* rather than raw prices,
so one model works whether a stock trades at 50 or 5,000, and it does not break
when prices move outside the range seen during training.
"""

from __future__ import annotations

import pandas as pd

DEFAULT_LAGS = 5
SMA_WINDOWS = (5, 10, 20)
VOL_WINDOW = 10


def min_history(n_lags: int = DEFAULT_LAGS) -> int:
    """Number of prices needed before the first complete feature row."""
    return max(max(SMA_WINDOWS), n_lags + 1, VOL_WINDOW + 1)


def build_features(close: pd.Series, n_lags: int = DEFAULT_LAGS) -> pd.DataFrame:
    """Build the feature matrix plus a `target` column.

    Columns
    -------
    ret_1 .. ret_n     : daily returns for the last n days (ret_1 = today's return)
    sma_ratio_k        : SMA_k / close - 1, how far price is from its k-day average
    volatility_10      : standard deviation of the last 10 daily returns
    target             : next day's return, close[t+1] / close[t] - 1 (NaN on the last row)

    Rows without a full history are dropped. The final row keeps a NaN target:
    it is the row used to forecast tomorrow.
    """
    close = close.astype(float)
    returns = close.pct_change()

    feats = pd.DataFrame(index=close.index)
    for i in range(1, n_lags + 1):
        feats[f"ret_{i}"] = returns.shift(i - 1)
    for k in SMA_WINDOWS:
        feats[f"sma_ratio_{k}"] = close.rolling(k).mean() / close - 1
    feats["volatility_10"] = returns.rolling(VOL_WINDOW).std()
    feats["target"] = close.shift(-1) / close - 1

    feature_cols = [c for c in feats.columns if c != "target"]
    return feats.dropna(subset=feature_cols)


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [c for c in features.columns if c != "target"]
