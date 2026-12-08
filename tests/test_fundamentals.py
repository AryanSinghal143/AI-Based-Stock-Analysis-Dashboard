import math

from stockdash.fundamentals import format_large_number, format_ratio, parse_info

AAPL_INFO = {
    "longName": "Apple Inc.", "sector": "Technology", "industry": "Consumer Electronics", "currency": "USD",
    "marketCap": 5078416097280, "trailingPE": 38.915367, "forwardPE": 33.044018, "trailingEps": 8.98,
    "priceToBook": 45.3, "dividendYield": 0.31,
}


def test_parse_info_reads_fields():
    f = parse_info(AAPL_INFO)
    assert f.name == "Apple Inc." and f.sector == "Technology" and f.currency == "USD"
    assert math.isclose(f.trailing_pe, 38.915367) and f.trailing_eps == 8.98
    assert f.dividend_yield_pct == 0.31
    assert f.has_ratios()


def test_parse_info_index_has_no_ratios():
    f = parse_info({"longName": "NIFTY 50", "currency": "INR", "trailingPE": None, "quoteType": "INDEX"})
    assert f is not None and f.name == "NIFTY 50"
    assert not f.has_ratios()


def test_parse_info_empty_or_junk_returns_none():
    assert parse_info(None) is None
    assert parse_info({}) is None
    assert parse_info({"longName": None, "trailingPE": "Infinity"}) is None


def test_bad_numbers_become_none():
    f = parse_info({"longName": "X", "trailingPE": float("nan"), "trailingEps": "abc", "marketCap": True})
    assert f.trailing_pe is None and f.trailing_eps is None and f.market_cap is None


def test_format_large_number():
    assert format_large_number(5.0784e12, "USD") == "$5.08 T"
    assert format_large_number(2.5e9, "INR") == "₹2.50 B"
    assert format_large_number(7.1e6, "CHF") == "7.10 M CHF"
    assert format_large_number(None, "USD") == "n/a"


def test_format_ratio():
    assert format_ratio(38.915) == "38.9"
    assert format_ratio(0.31, 2, "%") == "0.31%"
    assert format_ratio(None) == "n/a"


# ---------------------------------------------------------------- fetching with a fake Yahoo

import pandas as pd
import pytest

from stockdash.fundamentals import FundamentalsError, fetch_fundamentals


class FakeTicker:
    def __init__(self, info=None, info_error=False, fast=None, income=None, fast_error=False):
        self._info, self._info_error = info, info_error
        self._fast, self._fast_error, self._income = fast, fast_error, income
        self.info_calls = 0

    @property
    def info(self):
        self.info_calls += 1
        if self._info_error:
            raise RuntimeError("Too Many Requests")
        return self._info

    @property
    def fast_info(self):
        if self._fast_error:
            raise RuntimeError("blocked")
        return self._fast

    @property
    def quarterly_income_stmt(self):
        return self._income


def income(values):
    cols = pd.to_datetime(["2026-09-30", "2026-06-30", "2026-03-31", "2025-12-31", "2025-09-30"])
    return pd.DataFrame([values], index=["Net Income Common Stockholders"], columns=cols)


def no_sleep(_):
    pass


def test_fetch_uses_info_when_available():
    t = FakeTicker(info=AAPL_INFO)
    f = fetch_fundamentals("AAPL", ticker_factory=lambda s: t, sleep=no_sleep)
    assert f.trailing_pe == pytest.approx(38.915367) and f.source == "Yahoo Finance"


def test_fetch_retries_then_estimates_when_info_is_blocked():
    t = FakeTicker(info_error=True,
                   fast={"lastPrice": 100.0, "shares": 1_000.0, "marketCap": 100_000.0, "currency": "USD"},
                   income=income([600.0, 500.0, 500.0, 400.0, 999.0]))
    f = fetch_fundamentals("AAPL", ticker_factory=lambda s: t, retries=2, sleep=no_sleep)
    assert t.info_calls == 3  # first try + 2 retries
    assert f.trailing_eps == pytest.approx(2.0)  # (600+500+500+400) / 1000 shares
    assert f.trailing_pe == pytest.approx(50.0)  # 100 / 2
    assert f.market_cap == 100_000.0 and "Calculated" in f.source


def test_fetch_raises_when_everything_is_blocked():
    t = FakeTicker(info_error=True, fast_error=True)
    with pytest.raises(FundamentalsError):
        fetch_fundamentals("AAPL", ticker_factory=lambda s: t, sleep=no_sleep)


def test_fetch_index_does_not_raise():
    t = FakeTicker(info={"longName": "NIFTY 50", "quoteType": "INDEX"})
    f = fetch_fundamentals("^NSEI", ticker_factory=lambda s: t, sleep=no_sleep)
    assert f.name == "NIFTY 50" and not f.has_ratios()


def test_loss_making_company_has_no_pe():
    t = FakeTicker(info_error=True, fast={"lastPrice": 10.0, "shares": 100.0, "marketCap": 1000.0, "currency": "USD"},
                   income=income([-50.0, -50.0, -50.0, -50.0, 0.0]))
    f = fetch_fundamentals("LOSS", ticker_factory=lambda s: t, sleep=no_sleep)
    assert f.trailing_eps == pytest.approx(-2.0) and f.trailing_pe is None
