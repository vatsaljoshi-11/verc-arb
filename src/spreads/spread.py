from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SpreadDiagnostics:
    half_life: float
    ar1_phi: float
    mean: float
    volatility: float


@dataclass(frozen=True)
class SpreadResult:
    spread: pd.Series
    weights: pd.Series
    diagnostics: SpreadDiagnostics


class SpreadEngine:
    """Constructs pair and multivariate statistical arbitrage spreads."""

    @staticmethod
    def from_beta(log_prices: pd.DataFrame, beta: pd.Series, name: str = "vecm_spread") -> SpreadResult:
        aligned_beta = beta.loc[log_prices.columns].astype(float)
        spread = (log_prices @ aligned_beta).rename(name)
        return SpreadResult(
            spread=spread.dropna(),
            weights=aligned_beta,
            diagnostics=SpreadEngine.diagnostics(spread),
        )

    @staticmethod
    def pair_spread(y: pd.Series, x: pd.Series, hedge_ratio: float, intercept: float = 0.0) -> SpreadResult:
        aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
        spread = (aligned["y"] - intercept - hedge_ratio * aligned["x"]).rename(f"{y.name}_{x.name}_spread")
        weights = pd.Series({y.name or "y": 1.0, x.name or "x": -hedge_ratio})
        return SpreadResult(spread=spread, weights=weights, diagnostics=SpreadEngine.diagnostics(spread))

    @staticmethod
    def diagnostics(spread: pd.Series) -> SpreadDiagnostics:
        clean = spread.dropna().astype(float)
        if len(clean) < 3:
            return SpreadDiagnostics(half_life=np.nan, ar1_phi=np.nan, mean=float(clean.mean()), volatility=float(clean.std()))

        lagged = clean.shift(1).dropna()
        delta = clean.diff().dropna()
        aligned = pd.concat([delta.rename("delta"), lagged.rename("lagged")], axis=1).dropna()
        x = aligned["lagged"].to_numpy()
        y = aligned["delta"].to_numpy()
        slope = float(np.linalg.lstsq(np.column_stack([np.ones_like(x), x]), y, rcond=None)[0][1])
        phi = 1.0 + slope
        half_life = np.nan
        if 0 < phi < 1:
            half_life = float(-np.log(2) / np.log(phi))
        return SpreadDiagnostics(
            half_life=half_life,
            ar1_phi=phi,
            mean=float(clean.mean()),
            volatility=float(clean.std()),
        )

    @staticmethod
    def equilibrium_deviation(spread: pd.Series, window: int) -> pd.DataFrame:
        mean = spread.rolling(window).mean()
        std = spread.rolling(window).std()
        z = (spread - mean) / std.replace(0, np.nan)
        return pd.DataFrame({"spread": spread, "equilibrium_mean": mean, "equilibrium_vol": std, "zscore": z})

