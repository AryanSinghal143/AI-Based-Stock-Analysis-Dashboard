"""Company fundamentals (P/E, EPS, market cap...) from Yahoo Finance.

Fundamentals are optional extras: if Yahoo returns nothing (indices, unknown
symbols, rate limits), the dashboard simply hides the card.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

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
    source: str = "Yahoo Finance"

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


class FundamentalsError(Exception):
    """Yahoo could not be reached (rate limit or network); worth trying again later."""


NO_FUNDAMENTALS_TYPES = {"INDEX", "CURRENCY", "CRYPTOCURRENCY", "FUTURE", "MUTUALFUND"}
NET_INCOME_ROWS = ("Net Income Common Stockholders", "Net Income", "Diluted NI Availto Com Stockholders")


def _default_ticker(symbol: str):
    import yfinance as yf

    return yf.Ticker(symbol)


def _get(mapping, key):
    try:
        return mapping[key]
    except Exception:
        return None


def estimate_from_statements(ticker, base: Fundamentals | None = None) -> Fundamentals | None:
    """Backup when Yahoo's company-profile service refuses the request.

    Uses services that usually still answer: price and share count (fast_info) and the
    last four quarterly income statements. Trailing EPS = last 4 quarters' net income /
    shares; P/E = price / EPS; market cap = price x shares (as reported by fast_info).
    """
    try:
        fi = ticker.fast_info
    except Exception:
        return None
    price = _number(_get(fi, "lastPrice"))
    shares = _number(_get(fi, "shares"))
    market_cap = _number(_get(fi, "marketCap"))
    currency = _text(_get(fi, "currency"))
    eps = None
    try:
        q = ticker.quarterly_income_stmt
        row = next((q.loc[r] for r in NET_INCOME_ROWS if r in q.index), None)
        if row is not None:
            last4 = row.dropna().iloc[:4]
            if len(last4) == 4 and shares:
                eps = float(last4.sum()) / shares
    except Exception:
        pass
    pe = price / eps if (price and eps and eps > 0) else None
    if market_cap is None and pe is None and eps is None:
        return None
    return Fundamentals(
        name=base.name if base else None, sector=base.sector if base else None,
        industry=base.industry if base else None, currency=currency or (base.currency if base else None),
        market_cap=market_cap, trailing_pe=pe, forward_pe=None, trailing_eps=eps,
        price_to_book=None, dividend_yield_pct=None,
        source="Calculated from Yahoo Finance prices, share count and last 4 quarterly results",
    )


def fetch_fundamentals(symbol: str, ticker_factory: Callable = _default_ticker, retries: int = 2,
                       sleep: Callable[[float], None] = time.sleep) -> Fundamentals | None:
    """Download fundamentals for a symbol.

    Returns Fundamentals (possibly without ratios, e.g. for an index), or None when the
    symbol genuinely has no company data. Raises FundamentalsError when Yahoo could not be
    reached, so callers can avoid caching the failure and offer a retry.
    """
    try:
        ticker = ticker_factory(symbol)
    except Exception as exc:
        raise FundamentalsError(str(exc)) from exc

    info, failed = None, False
    for attempt in range(retries + 1):
        try:
            info = ticker.info
            failed = False
            break
        except Exception:
            failed = True
            if attempt < retries:
                sleep(1.5 * (attempt + 1))

    base = parse_info(info)
    if base and base.has_ratios():
        return base
    quote_type = (info or {}).get("quoteType")
    if symbol.startswith("^") or quote_type in NO_FUNDAMENTALS_TYPES:
        return base  # indices etc. really have no P/E or EPS

    estimate = estimate_from_statements(ticker, base)
    if estimate and estimate.has_ratios():
        return estimate
    if failed or base is None:
        raise FundamentalsError(f"Could not load fundamentals for {symbol} from Yahoo Finance.")
    return base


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
