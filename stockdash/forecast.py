"""Forecasting future prices beyond the last available date."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.offsets import BDay

from .features import build_features, feature_columns, min_history
from .models import ReturnModel

MAX_HORIZON = 60
# 1.96 standard deviations covers ~95% of a normal distribution.
Z_95 = 1.96


def forecast_prices(
    close: pd.Series,
    model: ReturnModel,
    horizon: int = 10,
    residual_std: float | None = None,
) -> pd.DataFrame:
    """Forecast the next `horizon` business days recursively.

    The model is trained on the full history. Each predicted price is appended
    to the series and used to build the features for the following day.
    Errors compound with every step, so the band widens with sqrt(step); treat
    anything beyond a few days as a rough indication only.

    Returns a frame indexed by future business date with columns
    Forecast, Lower, Upper (Lower/Upper only if `residual_std` is given).
    """
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError(f"Forecast horizon must be between 1 and {MAX_HORIZON} days.")

    features = build_features(close)
    labelled = features.dropna(subset=["target"])
    cols = feature_columns(features)
    model.fit(labelled[cols], labelled["target"])

    # Only the most recent prices are needed to build the next feature row.
    history = close.astype(float).iloc[-(min_history() + 5):].copy()
    future_dates = pd.date_range(close.index[-1] + BDay(1), periods=horizon, freq=BDay())

    forecasts = []
    for future_date in future_dates:
        last_row = build_features(history).iloc[[-1]]
        predicted_return = float(model.predict(last_row[cols])[0])
        next_price = float(history.iloc[-1]) * (1 + predicted_return)
        forecasts.append(next_price)
        history.loc[future_date] = next_price

    out = pd.DataFrame({"Forecast": forecasts}, index=future_dates)
    if residual_std is not None and np.isfinite(residual_std):
        steps = np.arange(1, horizon + 1)
        spread = Z_95 * residual_std * np.sqrt(steps)
        out["Lower"] = out["Forecast"] * np.exp(-spread)
        out["Upper"] = out["Forecast"] * np.exp(spread)
    return out
