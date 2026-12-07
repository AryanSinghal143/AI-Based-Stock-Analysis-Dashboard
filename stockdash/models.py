"""Prediction models and their evaluation.

All models predict the next-day *return*; prices are recovered as
close[t] * (1 + predicted_return). Three kinds of model are compared:

* Naive baseline       - tomorrow's price equals today's price.
* Moving Average (SMA) - tomorrow's price equals the k-day average.
* Linear Regression    - learned from lagged returns and moving-average ratios.
* Random Forest        - a non-linear model on the same features, for comparison.

A model is only useful if it beats the naive baseline, so the baseline is
always reported alongside the others.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import build_features, feature_columns


class ReturnModel:
    """Common interface: fit on features/target, predict next-day returns."""

    name = "Model"
    trainable = True

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReturnModel":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class NaiveModel(ReturnModel):
    name = "Naive (last price)"
    trainable = False

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X))


class MovingAverageModel(ReturnModel):
    trainable = False

    def __init__(self, window: int = 10):
        self.window = window
        self.name = f"Moving Average ({window}-day)"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        # Predicted price = SMA_k, so predicted return = SMA_k / close - 1.
        return X[f"sma_ratio_{self.window}"].to_numpy()


class SklearnModel(ReturnModel):
    def __init__(self, name: str, estimator):
        self.name = name
        self.estimator = estimator

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SklearnModel":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict(X)


def linear_regression() -> SklearnModel:
    # Scaling is fitted inside the pipeline, i.e. on training data only.
    return SklearnModel("Linear Regression", make_pipeline(StandardScaler(), LinearRegression()))


def random_forest(seed: int = 42) -> SklearnModel:
    return SklearnModel(
        "Random Forest",
        RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=seed, n_jobs=-1),
    )


MODEL_FACTORIES = {
    "Linear Regression": linear_regression,
    "Moving Average (10-day)": lambda: MovingAverageModel(10),
    "Moving Average (20-day)": lambda: MovingAverageModel(20),
    "Random Forest": random_forest,
    "Naive (last price)": NaiveModel,
}


def make_model(name: str) -> ReturnModel:
    try:
        return MODEL_FACTORIES[name]()
    except KeyError:
        raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_FACTORIES)}") from None


# ---------------------------------------------------------------- evaluation


def regression_metrics(actual: np.ndarray, predicted: np.ndarray, previous: np.ndarray) -> dict[str, float]:
    """Price-level error metrics plus directional accuracy.

    `previous` is the actual close on the day each prediction was made; it is
    used to check whether the model got the direction (up/down) right.
    """
    actual, predicted, previous = map(np.asarray, (actual, predicted, previous))
    actual_move = np.sign(actual - previous)
    predicted_move = np.sign(predicted - previous)
    # Only score days where the price moved and the model predicted a move;
    # a model that always predicts "no change" has no direction accuracy (NaN).
    scored = (actual_move != 0) & (predicted_move != 0)
    direction = float(np.mean(actual_move[scored] == predicted_move[scored]) * 100) if scored.any() else float("nan")
    return {
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "MAPE %": float(np.mean(np.abs((actual - predicted) / actual)) * 100),
        "R²": float(r2_score(actual, predicted)),
        "Direction Accuracy %": direction,
    }


@dataclass
class EvaluationResult:
    model_name: str
    metrics: dict[str, float]
    predictions: pd.DataFrame          # index=date predicted, columns Actual / Predicted
    test_returns_residual_std: float   # spread of return errors, used for forecast bands
    train_size: int
    test_size: int
    split_date: pd.Timestamp
    extra: dict = field(default_factory=dict)


def chronological_split(features: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: the oldest rows train, the newest rows test. Never shuffle."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1.")
    labelled = features.dropna(subset=["target"])
    split = int(len(labelled) * (1 - test_fraction))
    if split < 30 or len(labelled) - split < 10:
        raise ValueError("Not enough history: choose a longer date range (at least ~6 months).")
    return labelled.iloc[:split], labelled.iloc[split:]


def evaluate_model(close: pd.Series, model: ReturnModel, test_fraction: float = 0.2) -> EvaluationResult:
    """Train on the earlier part of the history and test on the most recent part.

    Each test prediction is a genuine one-step-ahead forecast: it uses only
    prices known on that day, and the model never saw any test-period data.
    """
    features = build_features(close)
    train, test = chronological_split(features, test_fraction)
    cols = feature_columns(features)

    model.fit(train[cols], train["target"])
    pred_returns = model.predict(test[cols])

    today_close = close.loc[test.index].to_numpy()
    actual_next = today_close * (1 + test["target"].to_numpy())
    predicted_next = today_close * (1 + pred_returns)

    # Predictions made on date t are for the next trading day.
    next_dates = close.index[close.index.get_indexer(test.index) + 1]
    predictions = pd.DataFrame({"Actual": actual_next, "Predicted": predicted_next}, index=next_dates)

    extra = {}
    if isinstance(model, SklearnModel) and hasattr(model.estimator, "named_steps"):
        lr = model.estimator.named_steps.get("linearregression")
        if lr is not None:
            extra["coefficients"] = pd.Series(lr.coef_, index=cols, name="Coefficient (scaled)")

    return EvaluationResult(
        model_name=model.name,
        metrics=regression_metrics(actual_next, predicted_next, today_close),
        predictions=predictions,
        test_returns_residual_std=float(np.std(test["target"].to_numpy() - pred_returns)),
        train_size=len(train),
        test_size=len(test),
        split_date=test.index[0],
        extra=extra,
    )


def compare_models(close: pd.Series, model_names: list[str] | None = None, test_fraction: float = 0.2) -> pd.DataFrame:
    """Evaluate several models on the same split and return a metrics table."""
    names = model_names or list(MODEL_FACTORIES)
    rows = {name: evaluate_model(close, make_model(name), test_fraction).metrics for name in names}
    return pd.DataFrame(rows).T.sort_values("RMSE")
