from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class PreprocessConfig:
    fill_method: str = "ffill"
    min_history_fraction: float = 0.95


class MarketDataPreprocessor:
    """Builds aligned price matrices and research features from OHLCV frames."""

    def __init__(self, config: PreprocessConfig | None = None) -> None:
        self.config = config or PreprocessConfig()

    def close_matrix(self, frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        closes = []
        for symbol, frame in frames.items():
            if "close" not in frame:
                raise KeyError(f"{symbol} frame is missing close column")
            series = frame["close"].astype(float).rename(symbol)
            closes.append(series)
        prices = pd.concat(closes, axis=1).sort_index()
        return self.handle_missing(prices)

    def handle_missing(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.config.fill_method == "ffill":
            cleaned = frame.ffill().bfill()
        elif self.config.fill_method == "drop":
            cleaned = frame.dropna()
        else:
            raise ValueError(f"Unsupported fill method: {self.config.fill_method}")

        min_obs = int(len(cleaned) * self.config.min_history_fraction)
        valid_cols = cleaned.count()[cleaned.count() >= min_obs].index
        return cleaned.loc[:, valid_cols].dropna()

    @staticmethod
    def arithmetic_returns(prices: pd.DataFrame) -> pd.DataFrame:
        return prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    @staticmethod
    def log_prices(prices: pd.DataFrame) -> pd.DataFrame:
        if (prices <= 0).any().any():
            raise ValueError("Log prices require strictly positive input prices")
        return np.log(prices)

    @classmethod
    def log_returns(cls, prices: pd.DataFrame) -> pd.DataFrame:
        return cls.log_prices(prices).diff().dropna()

    @staticmethod
    def rolling_volatility(returns: pd.DataFrame, window: int, annualization: float = 365 * 24) -> pd.DataFrame:
        return returns.rolling(window).std() * np.sqrt(annualization)

    @staticmethod
    def rolling_correlation(returns: pd.DataFrame, window: int) -> pd.DataFrame:
        return returns.rolling(window).corr()

    @staticmethod
    def zscore(frame: pd.DataFrame, window: int) -> pd.DataFrame:
        mean = frame.rolling(window).mean()
        std = frame.rolling(window).std()
        return (frame - mean) / std.replace(0, np.nan)

    @staticmethod
    def standardize(frame: pd.DataFrame) -> pd.DataFrame:
        scaler = StandardScaler()
        values = scaler.fit_transform(frame.dropna())
        return pd.DataFrame(values, index=frame.dropna().index, columns=frame.columns)


def synthetic_cointegrated_prices(
    n: int = 1500,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"),
    seed: int = 42,
) -> pd.DataFrame:
    """Generate crypto-like cointegrated log-price paths for offline demos/tests.

    A small number of common stochastic trends drives all assets while stationary
    idiosyncratic spreads keep them cointegrated. This lets the full research
    stack run without claiming live-market performance.
    """
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    regime = np.ones(n)
    regime[n // 3 : n // 2] = 1.85
    regime[int(n * 0.72) : int(n * 0.82)] = 2.35
    common_shocks = rng.normal(0.00010, 0.010 * regime, size=n)
    factor_shocks = rng.normal(0.00003, 0.0055 * regime, size=n)
    common_shocks[rng.choice(np.arange(30, n), size=max(2, n // 220), replace=False)] += rng.normal(0, 0.045, size=max(2, n // 220))
    common = np.cumsum(common_shocks)
    factor_2 = np.cumsum(factor_shocks)

    loadings = np.array(
        [
            [1.00, 0.20],
            [0.86, 0.35],
            [0.72, 0.60],
            [0.64, 0.42],
            [0.55, 0.75],
        ]
    )
    bases = np.log(np.array([45_000, 2_800, 95, 310, 0.58]))
    stationary = np.zeros((n, len(symbols)))
    phi = np.array([0.93, 0.90, 0.87, 0.91, 0.88])
    for t in range(1, n):
        local_phi = phi.copy()
        if int(n * 0.72) <= t < int(n * 0.82):
            local_phi = np.minimum(local_phi + 0.045, 0.985)
        stationary[t] = local_phi * stationary[t - 1] + rng.normal(0, np.array([0.012, 0.015, 0.026, 0.019, 0.032]) * regime[t])

    slow_idiosyncratic_drift = np.cumsum(rng.normal(0.0, 0.0018, size=(n, len(symbols))), axis=0)
    slow_idiosyncratic_drift -= slow_idiosyncratic_drift.mean(axis=1, keepdims=True)
    log_prices = bases + np.column_stack([common, factor_2]) @ loadings.T + stationary + slow_idiosyncratic_drift
    return pd.DataFrame(np.exp(log_prices), index=index, columns=symbols)
