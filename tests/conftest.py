import numpy as np
import pandas as pd
import pytest


def make_prices(n: int = 500, drift: float = 0.0005, vol: float = 0.015, seed: int = 0, start: float = 100.0) -> pd.Series:
    """Geometric random walk on business days."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, vol, n)
    prices = start * np.cumprod(1 + returns)
    index = pd.bdate_range("2022-01-03", periods=n)
    return pd.Series(prices, index=index, name="Close")


@pytest.fixture
def close() -> pd.Series:
    return make_prices()


@pytest.fixture
def ohlcv(close) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": close.shift(1).fillna(close.iloc[0]),
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": 1_000_000,
        }
    )
