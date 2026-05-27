from __future__ import annotations

import numpy as np

from src.preprocessing.transforms import MarketDataPreprocessor, synthetic_cointegrated_prices


def test_synthetic_prices_are_positive_and_aligned() -> None:
    prices = synthetic_cointegrated_prices(n=200, seed=7)
    assert prices.shape == (200, 5)
    assert np.isfinite(prices.to_numpy()).all()
    assert (prices > 0).all().all()


def test_log_returns_have_expected_shape() -> None:
    prices = synthetic_cointegrated_prices(n=120, seed=11)
    returns = MarketDataPreprocessor.log_returns(prices)
    assert returns.shape[0] == 119
    assert returns.shape[1] == prices.shape[1]

