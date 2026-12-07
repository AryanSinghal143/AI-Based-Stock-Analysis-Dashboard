"""Trend analysis: is the stock moving up, down or sideways?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .indicators import rsi, sma


@dataclass
class TrendResult:
    trend: str                 # "Uptrend", "Downtrend" or "Sideways"
    slope_pct_per_day: float   # regression slope as % of mean price per day
    r_squared: float           # how well a straight line fits the window
    price_vs_sma20: str        # "above" / "below"
    sma20_vs_sma50: str        # "above" / "below"
    rsi: float
    rsi_state: str             # "Overbought", "Oversold" or "Neutral"
    period_change_pct: float
    window: int


def linear_trend(close: pd.Series) -> tuple[float, float]:
    """Fit close = a + b*t by least squares; return (slope % per day, R^2)."""
    y = close.to_numpy(dtype=float)
    t = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(t, y, 1)
    fitted = intercept + slope * t
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return float(slope / y.mean() * 100), r2


def analyze_trend(close: pd.Series, window: int = 60, threshold_pct: float = 0.05) -> TrendResult:
    """Classify the trend over the last `window` trading days.

    The trend is "Uptrend"/"Downtrend" when the regression slope exceeds
    `threshold_pct` % of the average price per day AND the moving averages agree;
    otherwise it is "Sideways".
    """
    if len(close) < max(window, 50):
        raise ValueError(f"Need at least {max(window, 50)} trading days for trend analysis.")

    recent = close.iloc[-window:]
    slope_pct, r2 = linear_trend(recent)

    last = float(close.iloc[-1])
    sma20 = float(sma(close, 20).iloc[-1])
    sma50 = float(sma(close, 50).iloc[-1])
    rsi_now = float(rsi(close).iloc[-1])

    ma_bullish = last > sma20 > sma50
    ma_bearish = last < sma20 < sma50
    if slope_pct > threshold_pct and ma_bullish:
        trend = "Uptrend"
    elif slope_pct < -threshold_pct and ma_bearish:
        trend = "Downtrend"
    elif slope_pct > threshold_pct * 2:
        trend = "Uptrend"
    elif slope_pct < -threshold_pct * 2:
        trend = "Downtrend"
    else:
        trend = "Sideways"

    if rsi_now >= 70:
        rsi_state = "Overbought"
    elif rsi_now <= 30:
        rsi_state = "Oversold"
    else:
        rsi_state = "Neutral"

    return TrendResult(
        trend=trend,
        slope_pct_per_day=slope_pct,
        r_squared=r2,
        price_vs_sma20="above" if last > sma20 else "below",
        sma20_vs_sma50="above" if sma20 > sma50 else "below",
        rsi=rsi_now,
        rsi_state=rsi_state,
        period_change_pct=(last / float(recent.iloc[0]) - 1) * 100,
        window=window,
    )
