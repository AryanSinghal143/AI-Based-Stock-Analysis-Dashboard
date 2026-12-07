from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from stockdash.data import DataError, clean_ohlcv, normalize_symbol, parse_symbol_list, validate_dates


@pytest.mark.parametrize("raw, expected", [("aapl", "AAPL"), (" tcs.ns ", "TCS.NS"), ("^nsei", "^NSEI"), ("BRK-B", "BRK-B")])
def test_normalize_symbol(raw, expected):
    assert normalize_symbol(raw) == expected


@pytest.mark.parametrize("bad", ["", "   ", "AAPL; DROP", "A" * 25, "AA PL"])
def test_normalize_symbol_rejects_invalid(bad):
    with pytest.raises(DataError):
        normalize_symbol(bad)


def test_parse_symbol_list_dedupes_and_skips_blanks():
    assert parse_symbol_list("aapl, msft,, AAPL , tcs.ns") == ["AAPL", "MSFT", "TCS.NS"]


def test_validate_dates():
    today = date.today()
    validate_dates(today - timedelta(days=10), today)
    with pytest.raises(DataError):
        validate_dates(today, today - timedelta(days=1))
    with pytest.raises(DataError):
        validate_dates(today - timedelta(days=1), today + timedelta(days=5))


def test_clean_ohlcv_flattens_multiindex_and_sorts(ohlcv):
    raw = ohlcv.iloc[::-1].copy()
    raw.columns = pd.MultiIndex.from_product([raw.columns, ["AAPL"]])
    cleaned = clean_ohlcv(raw)
    assert list(cleaned.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert cleaned.index.is_monotonic_increasing


def test_clean_ohlcv_drops_bad_rows(ohlcv):
    raw = ohlcv.copy()
    raw.iloc[5, raw.columns.get_loc("Close")] = np.nan
    raw.iloc[6, raw.columns.get_loc("Close")] = -1
    raw = pd.concat([raw, raw.iloc[[10]]])  # duplicate date
    cleaned = clean_ohlcv(raw)
    assert len(cleaned) == len(ohlcv) - 2
    assert (cleaned["Close"] > 0).all()
    assert not cleaned.index.duplicated().any()


def test_clean_ohlcv_empty_raises():
    with pytest.raises(DataError):
        clean_ohlcv(pd.DataFrame())
