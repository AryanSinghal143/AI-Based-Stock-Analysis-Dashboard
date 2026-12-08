"""Company fundamentals (P/E, EPS, market cap...) from Yahoo Finance.

Fundamentals are optional extras: if Yahoo returns nothing (indices, unknown
symbols, rate limits), the dashboard simply hides the card.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CURRENCY_SYMBOLS = {"USD": "$", "INR": "₹", "EUR": "€", "GBP": "£", "JPY": "¥"}


@dataclass
class Fundamentals:
    name: str | None
    sector: str | None
    industry: str | None
    currency: str | None
    market_cap: float | None
    trailing_pe: float | None
    forward_pe: float | None
    trailing_eps: float | None
    price_to_book: float | None
    dividend_yield_pct: float | None

    def has_ratios(self) -> bool:
        """True when at least one valuation number is available."""
        return any(v is not None for v in (self.market_cap, self.trailing_pe, self.forward_pe,
                                           self.trailing_eps, self.price_to_book, self.dividend_yield_pct))


def _number(value) -> float | None:
    """Return a finite float, or None for missing, text or NaN values."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _text(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def parse_info(info: dict | None) -> Fundamentals | None:
    """Turn a yfinance ``Ticker.info`` dictionary into Fundamentals, or None if it is empty."""
    if not info:
        return None
    f = Fundamentals(
        name=_text(info.get("longName")) or _text(info.get("shortName")),
        sector=_text(info.get("sector")),
        industry=_text(info.get("industry")),
        currency=_text(info.get("currency")),
        market_cap=_number(info.get("marketCap")),
        trailing_pe=_number(info.get("trailingPE")),
        forward_pe=_number(info.get("forwardPE")),
        trailing_eps=_number(info.get("trailingEps")),
        price_to_book=_number(info.get("priceToBook")),
        # yfinance 1.x reports dividend yield already as a percentage (0.31 means 0.31%).
        dividend_yield_pct=_number(info.get("dividendYield")),
    )
    return f if (f.name or f.has_ratios()) else None


def fetch_fundamentals(symbol: str) -> Fundamentals | None:
    """Download fundamentals; never raises, returns None when Yahoo has nothing."""
    try:
        import yfinance as yf

        return parse_info(yf.Ticker(symbol).info)
    except Exception:  # network errors, rate limits, unknown symbols
        return None


def format_large_number(value: float | None, currency: str | None = None) -> str:
    """5.08e12 -> '$5.08 T'. Returns 'n/a' for missing values."""
    if value is None:
        return "n/a"
    prefix = CURRENCY_SYMBOLS.get(currency or "", "")
    suffix = "" if prefix or not currency else f" {currency}"
    for size, unit in ((1e12, " T"), (1e9, " B"), (1e6, " M")):
        if abs(value) >= size:
            return f"{prefix}{value / size:,.2f}{unit}{suffix}"
    return f"{prefix}{value:,.0f}{suffix}"


def format_ratio(value: float | None, decimals: int = 1, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:,.{decimals}f}{unit}"
