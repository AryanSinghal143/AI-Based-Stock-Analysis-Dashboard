"""Fetching and cleaning historical stock data from Yahoo Finance."""

from __future__ import annotations

import re
from datetime import date

import pandas as pd

OHLCV_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Letters, digits, dot, dash, caret and equals cover symbols such as
# AAPL, TCS.NS, BRK-B, ^NSEI and EURUSD=X.
_SYMBOL_PATTERN = re.compile(r"^[A-Z0-9.\-\^=]{1,20}$")


class DataError(Exception):
    """Raised when stock data cannot be fetched or is unusable."""


def normalize_symbol(symbol: str) -> str:
    """Trim and upper-case a ticker symbol, rejecting obviously invalid input."""
    cleaned = (symbol or "").strip().upper()
    if not cleaned:
        raise DataError("Please enter a stock symbol.")
    if not _SYMBOL_PATTERN.match(cleaned):
        raise DataError(f"'{symbol}' is not a valid stock symbol.")
    return cleaned


def parse_symbol_list(text: str) -> list[str]:
    """Split a comma-separated list of symbols, dropping blanks and duplicates."""
    symbols: list[str] = []
    for part in (text or "").split(","):
        if part.strip():
            symbol = normalize_symbol(part)
            if symbol not in symbols:
                symbols.append(symbol)
    return symbols


def validate_dates(start: date, end: date) -> None:
    if start >= end:
        raise DataError("Start date must be before end date.")
    if end > date.today():
        raise DataError("End date cannot be in the future.")


def clean_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a tidy OHLCV frame: single-level columns, sorted date index, no gaps."""
    if raw is None or raw.empty:
        raise DataError("No data returned for this symbol and date range.")

    df = raw.copy()
    # yfinance returns (field, ticker) MultiIndex columns for single tickers too.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Data is missing columns: {', '.join(missing)}")

    df = df[OHLCV_COLUMNS]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["Close"])
    df[["Open", "High", "Low"]] = df[["Open", "High", "Low"]].ffill()
    df["Volume"] = df["Volume"].fillna(0)
    df = df[df["Close"] > 0]

    if df.empty:
        raise DataError("No valid price data after cleaning.")
    return df


def fetch_stock_data(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Download daily OHLCV data for one symbol and clean it."""
    import yfinance as yf  # imported lazily so tests don't need network access

    symbol = normalize_symbol(symbol)
    validate_dates(start, end)
    try:
        raw = yf.download(
            symbol,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:  # network errors, rate limits, etc.
        raise DataError(f"Could not download data for {symbol}: {exc}") from exc

    try:
        return clean_ohlcv(raw)
    except DataError as exc:
        raise DataError(f"{symbol}: {exc}") from exc
