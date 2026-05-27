from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import cvxpy as cp
except Exception:  # pragma: no cover - optional import failure is surfaced at solve time.
    cp = None


@dataclass(frozen=True)
class PortfolioConstraints:
    max_leverage: float = 2.0
    max_position_weight: float = 0.35
    beta_neutrality_tolerance: float = 0.05
    risk_aversion: float = 5.0
    transaction_penalty: float = 0.01


@dataclass(frozen=True)
class OptimizationResult:
    weights: pd.Series
    expected_return: float
    ex_ante_volatility: float
    leverage: float
    status: str


class PortfolioOptimizer:
    """Convex portfolio construction for market-neutral stat-arb baskets."""

    def __init__(self, constraints: PortfolioConstraints | None = None) -> None:
        self.constraints = constraints or PortfolioConstraints()

    def optimize(
        self,
        alpha: pd.Series,
        covariance: pd.DataFrame,
        previous_weights: pd.Series | None = None,
        market_beta: pd.Series | None = None,
    ) -> OptimizationResult:
        if cp is None:
            raise RuntimeError("cvxpy is required for PortfolioOptimizer.optimize")

        assets = list(alpha.index)
        sigma = covariance.reindex(index=assets, columns=assets).fillna(0.0).to_numpy()
        sigma = 0.5 * (sigma + sigma.T) + np.eye(len(assets)) * 1e-8
        mu = alpha.astype(float).to_numpy()
        prev = (
            previous_weights.reindex(assets).fillna(0.0).to_numpy()
            if previous_weights is not None
            else np.zeros(len(assets))
        )

        weights = cp.Variable(len(assets))
        objective = cp.Maximize(
            mu @ weights
            - self.constraints.risk_aversion * cp.quad_form(weights, sigma)
            - self.constraints.transaction_penalty * cp.norm1(weights - prev)
        )
        constraints = [
            cp.sum(weights) == 0.0,
            cp.norm1(weights) <= self.constraints.max_leverage,
            weights <= self.constraints.max_position_weight,
            weights >= -self.constraints.max_position_weight,
        ]
        if market_beta is not None:
            beta = market_beta.reindex(assets).fillna(1.0).to_numpy()
            constraints.extend(
                [
                    beta @ weights <= self.constraints.beta_neutrality_tolerance,
                    beta @ weights >= -self.constraints.beta_neutrality_tolerance,
                ]
            )

        problem = cp.Problem(objective, constraints)
        problem.solve(solver=cp.CLARABEL, verbose=False)
        if weights.value is None:
            problem.solve(solver=cp.SCS, verbose=False)
        if weights.value is None:
            solution = np.zeros(len(assets))
            status = problem.status
        else:
            solution = np.asarray(weights.value).reshape(-1)
            solution[np.abs(solution) < 1e-8] = 0.0
            status = problem.status

        result_weights = pd.Series(solution, index=assets, name="weight")
        ex_ante_vol = float(np.sqrt(max(result_weights.to_numpy() @ sigma @ result_weights.to_numpy(), 0.0)))
        return OptimizationResult(
            weights=result_weights,
            expected_return=float(alpha @ result_weights),
            ex_ante_volatility=ex_ante_vol,
            leverage=float(result_weights.abs().sum()),
            status=status,
        )

    def spread_target_weights(
        self,
        spread_weights: pd.Series,
        signal_position: float,
        covariance: pd.DataFrame | None = None,
        target_gross: float = 1.0,
    ) -> pd.Series:
        """Convert a spread direction into market-neutral dollar weights.

        The spread vector lives in log-price space. We project it into a dollar
        basket with zero net exposure and bounded gross leverage so backtest PnL
        is based on realistic portfolio returns rather than raw spread points.
        """
        raw = signal_position * spread_weights.astype(float)
        centered = raw - raw.mean()
        gross = centered.abs().sum()
        if gross <= 1e-12:
            return centered
        weights = centered / gross * min(target_gross, self.constraints.max_leverage)
        weights = weights.clip(-self.constraints.max_position_weight, self.constraints.max_position_weight)
        if covariance is not None and not covariance.empty:
            weights = self.volatility_target(weights, covariance, target_vol_per_bar=None)
        return weights.rename("target_weight")

    @staticmethod
    def inverse_vol_risk_parity(returns: pd.DataFrame, target_gross: float = 1.0) -> pd.Series:
        vol = returns.std().replace(0, np.nan)
        inv_vol = 1.0 / vol
        weights = inv_vol / inv_vol.sum() * target_gross
        return weights.fillna(0.0).rename("risk_parity_weight")

    @staticmethod
    def volatility_target(
        weights: pd.Series,
        covariance: pd.DataFrame,
        target_vol_per_bar: float | None,
        max_scale: float = 3.0,
    ) -> pd.Series:
        if target_vol_per_bar is None:
            return weights
        cov = covariance.reindex(index=weights.index, columns=weights.index).fillna(0.0).to_numpy()
        current_vol = float(np.sqrt(max(weights.to_numpy() @ cov @ weights.to_numpy(), 0.0)))
        if current_vol <= 1e-12:
            return weights
        scale = min(target_vol_per_bar / current_vol, max_scale)
        return (weights * scale).rename(weights.name)

