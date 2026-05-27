from __future__ import annotations

from src.econometrics.johansen import JohansenCointegrationEngine
from src.econometrics.vecm import VECMEngine
from src.preprocessing.transforms import MarketDataPreprocessor, synthetic_cointegrated_prices


def test_johansen_finds_nonzero_rank_on_synthetic_prices() -> None:
    prices = synthetic_cointegrated_prices(n=500, seed=42)
    log_prices = MarketDataPreprocessor.log_prices(prices)
    result = JohansenCointegrationEngine(k_ar_diff=1).fit(log_prices)
    assert result.rank >= 1
    assert "BTCUSDT" in result.normalized_beta.index


def test_vecm_returns_alpha_beta_dimensions() -> None:
    prices = synthetic_cointegrated_prices(n=500, seed=42)
    log_prices = MarketDataPreprocessor.log_prices(prices)
    result = VECMEngine(k_ar_diff=1, coint_rank=1).fit(log_prices)
    assert result.alpha.shape == (5, 1)
    assert result.beta.shape == (5, 1)

