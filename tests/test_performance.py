"""Performance tests: each step must finish within a time budget.

Budgets are about 5-10x the times measured on a 4-core cloud machine, so the
tests catch real slow-downs (for example an accidental loop over every row)
without failing on a slower laptop. Data is synthetic, so no network is used.
Run only these with:  pytest tests/test_performance.py -v
"""

import time

import pytest

from stockdash import indicators
from stockdash.forecast import forecast_prices
from stockdash.models import compare_models, evaluate_model, make_model
from stockdash.trend import analyze_trend

from .conftest import make_prices

FIVE_YEARS = 5 * 252
TWENTY_YEARS = 20 * 252


def best_time(fn, repeats: int = 3) -> float:
    """Fastest of a few runs, in seconds (ignores one-off pauses on a busy machine)."""
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


@pytest.fixture(scope="module")
def five_years():
    return make_prices(FIVE_YEARS)


@pytest.fixture(scope="module")
def twenty_years():
    return make_prices(TWENTY_YEARS)


def test_indicators_are_fast_on_20_years(twenty_years):
    def run():
        indicators.sma(twenty_years, 200)
        indicators.ema(twenty_years, 20)
        indicators.rsi(twenty_years)
        indicators.macd(twenty_years)
        indicators.annualized_volatility(twenty_years)
        indicators.max_drawdown(twenty_years)
        indicators.moving_average_crossovers(twenty_years)

    assert best_time(run) < 0.25


def test_trend_analysis_is_fast(twenty_years):
    assert best_time(lambda: analyze_trend(twenty_years)) < 0.1


def test_linear_regression_trains_quickly(five_years):
    assert best_time(lambda: evaluate_model(five_years, make_model("Linear Regression"))) < 0.3


def test_random_forest_trains_within_budget(five_years):
    assert best_time(lambda: evaluate_model(five_years, make_model("Random Forest")), repeats=2) < 4.0


def test_model_comparison_within_budget(five_years):
    assert best_time(lambda: compare_models(five_years), repeats=2) < 5.0


def test_forecast_within_budget(five_years):
    model = "Linear Regression"
    assert best_time(lambda: forecast_prices(five_years, make_model(model), 60, 0.01), repeats=2) < 3.0


def test_time_grows_roughly_linearly_with_history():
    """4x more data should not take more than ~10x longer (no hidden quadratic step)."""
    short, long = make_prices(FIVE_YEARS), make_prices(TWENTY_YEARS)
    model = "Linear Regression"
    t_short = best_time(lambda: evaluate_model(short, make_model(model)))
    t_long = best_time(lambda: evaluate_model(long, make_model(model)))
    assert t_long < max(10 * t_short, 0.05)
