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
