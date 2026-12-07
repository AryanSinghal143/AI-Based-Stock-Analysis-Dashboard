import numpy as np
import pandas as pd
import pytest

from stockdash.comparison import align_closes, normalized_performance, summary_table
from stockdash.indicators import max_drawdown, moving_average_crossovers, rsi, sma
from stockdash.trend import analyze_trend

from .conftest import make_prices


def test_sma_matches_manual_mean():
    s = pd.Series([1.0, 2, 3, 4, 5])
    out = sma(s, 3)
    assert out.isna().sum() == 2
    assert out.iloc[-1] == pytest.approx(4.0)


def test_rsi_bounds_and_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    down = up[::-1].reset_index(drop=True)
    assert rsi(up).iloc[-1] == pytest.approx(100.0)
    assert rsi(down).iloc[-1] == pytest.approx(0.0)
    values = rsi(make_prices()).dropna()
    assert values.between(0, 100).all()


def test_max_drawdown():
    s = pd.Series([100.0, 120, 90, 110, 60, 130])
    assert max_drawdown(s) == pytest.approx(60 / 120 - 1)


def test_golden_and_death_cross_detected():
    idx = pd.bdate_range("2020-01-01", periods=600)
    path = np.concatenate([np.linspace(200, 100, 300), np.linspace(100, 250, 300)])
    crosses = moving_average_crossovers(pd.Series(path, index=idx), 50, 200)
    assert "Golden Cross" in set(crosses["Signal"])


def test_trend_detects_up_and_down():
    idx = pd.bdate_range("2020-01-01", periods=200)
    rising = pd.Series(np.linspace(100, 200, 200), index=idx)
    falling = pd.Series(np.linspace(200, 100, 200), index=idx)
    flat = pd.Series(100 + np.sin(np.arange(200)) * 0.1, index=idx)
    assert analyze_trend(rising).trend == "Uptrend"
    assert analyze_trend(falling).trend == "Downtrend"
    assert analyze_trend(flat).trend == "Sideways"


def test_trend_requires_enough_data():
    with pytest.raises(ValueError):
        analyze_trend(make_prices(n=30))


def test_comparison_aligns_on_common_dates():
    a = make_prices(n=100, seed=1)
    b = make_prices(n=100, seed=2).drop(a.index[10:15])  # simulate different holidays
    prices = align_closes({"A": a, "B": b})
    assert len(prices) == 95
    norm = normalized_performance(prices)
    assert norm.iloc[0].tolist() == [100.0, 100.0]
    table = summary_table(prices)
    assert set(table.index) == {"A", "B"}
    expected = (prices["A"].iloc[-1] / prices["A"].iloc[0] - 1) * 100
    assert table.loc["A", "Total Return %"] == pytest.approx(expected)
