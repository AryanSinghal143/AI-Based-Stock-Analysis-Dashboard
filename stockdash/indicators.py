"""Technical indicators computed from closing prices."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR = 252


def sma(close: pd.Series, window: int) -> pd.Series:
    """Simple moving average."""
    return close.rolling(window=window, min_periods=window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    """Exponential moving average."""
    return close.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing (values 0-100)."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    # No losses in the window means RSI is 100.
    out = out.where(avg_loss != 0, 100.0)
    return out.where(avg_gain.notna())


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line and histogram."""
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame(
        {"MACD": macd_line, "Signal": signal_line, "Histogram": macd_line - signal_line}
    )


def daily_returns(close: pd.Series) -> pd.Series:
    return close.pct_change()


def annualized_volatility(close: pd.Series) -> float:
    """Standard deviation of daily returns scaled to a year, as a fraction."""
    returns = daily_returns(close).dropna()
    if len(returns) < 2:
        return float("nan")
    return float(returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def max_drawdown(close: pd.Series) -> float:
    """Largest peak-to-trough fall, as a negative fraction (e.g. -0.25)."""
    running_peak = close.cummax()
    drawdown = close / running_peak - 1
    return float(drawdown.min())


def moving_average_crossovers(close: pd.Series, short: int = 50, long: int = 200) -> pd.DataFrame:
    """Dates where the short SMA crosses the long SMA.

    A 'Golden Cross' is the short average moving above the long one;
    a 'Death Cross' is the opposite.
    """
    short_ma, long_ma = sma(close, short), sma(close, long)
    above = (short_ma > long_ma).astype(float).where(long_ma.notna())
    change = above.diff()
    events = []
    for ts, value in change.items():
        if value == 1:
            events.append((ts, "Golden Cross", close[ts]))
        elif value == -1:
            events.append((ts, "Death Cross", close[ts]))
    return pd.DataFrame(events, columns=["Date", "Signal", "Close"])
