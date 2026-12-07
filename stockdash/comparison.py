"""Comparing the performance of several stocks over the same period."""

from __future__ import annotations

import pandas as pd

from .indicators import annualized_volatility, daily_returns, max_drawdown


def align_closes(closes: dict[str, pd.Series]) -> pd.DataFrame:
    """Put closing prices side by side, keeping only dates every stock traded.

    Markets have different holidays (e.g. NSE vs NYSE), so we use the
    intersection of dates to compare like with like.
    """
    if not closes:
        raise ValueError("No stocks to compare.")
    frame = pd.DataFrame(closes).dropna(how="any")
    if frame.empty:
        raise ValueError("The selected stocks have no trading days in common.")
    return frame


def normalized_performance(prices: pd.DataFrame) -> pd.DataFrame:
    """Rebase every column to 100 on the first common date."""
    return prices / prices.iloc[0] * 100


def summary_table(prices: pd.DataFrame) -> pd.DataFrame:
    """Return, volatility, drawdown and best/worst day for each stock."""
    rows = []
    for symbol in prices.columns:
        close = prices[symbol]
        returns = daily_returns(close).dropna()
        rows.append(
            {
                "Symbol": symbol,
                "Start Price": close.iloc[0],
                "End Price": close.iloc[-1],
                "Total Return %": (close.iloc[-1] / close.iloc[0] - 1) * 100,
                "Annual Volatility %": annualized_volatility(close) * 100,
                "Max Drawdown %": max_drawdown(close) * 100,
                "Best Day %": returns.max() * 100 if len(returns) else float("nan"),
                "Worst Day %": returns.min() * 100 if len(returns) else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("Symbol").sort_values("Total Return %", ascending=False)


def return_correlation(prices: pd.DataFrame) -> pd.DataFrame:
    """Correlation of daily returns between stocks."""
    return prices.pct_change().dropna().corr()
