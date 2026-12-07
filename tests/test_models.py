import numpy as np
import pandas as pd
import pytest

from stockdash.features import build_features, feature_columns
from stockdash.forecast import forecast_prices
from stockdash.models import (
    MODEL_FACTORIES,
    NaiveModel,
    chronological_split,
    compare_models,
    evaluate_model,
    linear_regression,
    make_model,
    regression_metrics,
)

from .conftest import make_prices


def test_features_do_not_use_future_prices(close):
    """Changing a future price must not change any earlier feature row."""
    base = build_features(close)
    tampered = close.copy()
    tampered.iloc[300:] *= 3
    changed = build_features(tampered)
    cols = feature_columns(base)
    cutoff = close.index[299]
    pd.testing.assert_frame_equal(base.loc[:cutoff, cols], changed.loc[:cutoff, cols])


def test_target_is_next_day_return(close):
    feats = build_features(close)
    t = feats.index[10]
    i = close.index.get_loc(t)
    assert feats.loc[t, "target"] == pytest.approx(close.iloc[i + 1] / close.iloc[i] - 1)
    assert np.isnan(feats["target"].iloc[-1])


def test_split_is_chronological(close):
    train, test = chronological_split(build_features(close), 0.2)
    assert train.index.max() < test.index.min()
    assert len(test) == pytest.approx(0.2 * (len(train) + len(test)), abs=1)


def test_split_rejects_short_history():
    with pytest.raises(ValueError):
        chronological_split(build_features(make_prices(n=40)), 0.2)


def test_metrics_perfect_prediction():
    actual = np.array([10.0, 11, 12])
    m = regression_metrics(actual, actual, previous=np.array([9.0, 10, 13]))
    assert m["RMSE"] == 0 and m["MAE"] == 0 and m["Direction Accuracy %"] == 100


def test_naive_model_predicts_previous_close(close):
    result = evaluate_model(close, NaiveModel())
    pred = result.predictions
    # The naive prediction for each day is the previous day's actual close.
    prev_close = close.shift(1).loc[pred.index]
    np.testing.assert_allclose(pred["Predicted"], prev_close)
    assert np.isnan(result.metrics["Direction Accuracy %"])


def test_linear_regression_learns_a_real_pattern():
    """On a series with strong momentum, regression should beat the naive baseline."""
    rng = np.random.default_rng(3)
    n = 800
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.6 * r[i - 1] + rng.normal(0, 0.01)
    close = pd.Series(100 * np.cumprod(1 + r), index=pd.bdate_range("2020-01-01", periods=n))
    lr = evaluate_model(close, linear_regression())
    naive = evaluate_model(close, NaiveModel())
    assert lr.metrics["RMSE"] < naive.metrics["RMSE"]
    assert lr.metrics["Direction Accuracy %"] > 60


def test_compare_models_runs_all(close):
    table = compare_models(close)
    assert set(table.index) == set(MODEL_FACTORIES)
    assert table["RMSE"].is_monotonic_increasing


def test_unknown_model():
    with pytest.raises(ValueError):
        make_model("Magic")


@pytest.mark.parametrize("name", list(MODEL_FACTORIES))
def test_forecast_shape_and_dates(close, name):
    fc = forecast_prices(close, make_model(name), horizon=7, residual_std=0.01)
    assert len(fc) == 7
    assert fc.index.min() > close.index.max()
    assert (fc.index.dayofweek < 5).all()
    assert (fc["Lower"] <= fc["Forecast"]).all() and (fc["Forecast"] <= fc["Upper"]).all()
    widths = (fc["Upper"] - fc["Lower"]) / fc["Forecast"]
    assert widths.is_monotonic_increasing


def test_forecast_naive_is_flat(close):
    fc = forecast_prices(close, NaiveModel(), horizon=5)
    np.testing.assert_allclose(fc["Forecast"], close.iloc[-1])


def test_forecast_rejects_bad_horizon(close):
    with pytest.raises(ValueError):
        forecast_prices(close, NaiveModel(), horizon=0)
