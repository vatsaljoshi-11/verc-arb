from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


@dataclass(frozen=True)
class HedgeRatioResult:
    target: str
    hedge_assets: list[str]
    ratios: pd.Series
    intercept: float
    residual: pd.Series
    r_squared: float


class OLSHedgeRatioEngine:
    """Static OLS hedge-ratio estimator.

    OLS is useful as a diagnostic baseline, but it imposes a directional target
    asset and assumes stable coefficients. VECM/Johansen beta vectors are more
    natural for multivariate equilibrium spreads because they estimate stationary
    combinations jointly.
    """

    def fit(self, log_prices: pd.DataFrame, target: str, hedge_assets: list[str] | None = None) -> HedgeRatioResult:
        clean = log_prices.dropna().astype(float)
        hedge_assets = hedge_assets or [col for col in clean.columns if col != target]
        x = clean[hedge_assets].to_numpy()
        y = clean[target].to_numpy()
        model = LinearRegression().fit(x, y)
        fitted = model.predict(x)
        residual = pd.Series(y - fitted, index=clean.index, name=f"{target}_ols_residual")
        ratios = pd.Series(model.coef_, index=hedge_assets, name="hedge_ratio")
        return HedgeRatioResult(
            target=target,
            hedge_assets=hedge_assets,
            ratios=ratios,
            intercept=float(model.intercept_),
            residual=residual,
            r_squared=float(model.score(x, y)),
        )


class RollingHedgeRatioEngine:
    """Rolling OLS hedge ratios for adaptive pair/multileg spreads."""

    def __init__(self, window: int, step: int = 1) -> None:
        self.window = window
        self.step = step
        self.static_engine = OLSHedgeRatioEngine()

    def fit(self, log_prices: pd.DataFrame, target: str, hedge_assets: list[str] | None = None) -> pd.DataFrame:
        clean = log_prices.dropna().astype(float)
        rows = []
        for end in range(self.window, len(clean) + 1, self.step):
            window_frame = clean.iloc[end - self.window : end]
            result = self.static_engine.fit(window_frame, target=target, hedge_assets=hedge_assets)
            row = result.ratios.copy()
            row["intercept"] = result.intercept
            row["r_squared"] = result.r_squared
            row.name = clean.index[end - 1]
            rows.append(row)
        return pd.DataFrame(rows)

    def residual_series(self, log_prices: pd.DataFrame, target: str, hedge_assets: list[str] | None = None) -> pd.Series:
        clean = log_prices.dropna().astype(float)
        hedge_assets = hedge_assets or [col for col in clean.columns if col != target]
        ratios = self.fit(clean, target=target, hedge_assets=hedge_assets)
        residual = pd.Series(index=clean.index, dtype=float, name=f"{target}_rolling_residual")

        for timestamp, row in ratios.iterrows():
            y = clean.loc[timestamp, target]
            x = clean.loc[timestamp, hedge_assets]
            residual.loc[timestamp] = y - float(row["intercept"]) - float(x @ row[hedge_assets])
        return residual.dropna()


@dataclass
class KalmanState:
    beta: np.ndarray
    covariance: np.ndarray


class KalmanHedgeRatioEngine:
    """Lightweight random-walk Kalman filter for time-varying pair hedge ratios."""

    def __init__(self, process_variance: float = 1e-5, observation_variance: float = 1e-3) -> None:
        self.process_variance = process_variance
        self.observation_variance = observation_variance

    def fit_pair(self, y: pd.Series, x: pd.Series) -> pd.DataFrame:
        aligned = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
        state = KalmanState(beta=np.zeros(2), covariance=np.eye(2))
        rows = []

        for timestamp, values in aligned.iterrows():
            observation_vector = np.array([1.0, values["x"]])
            prediction_cov = state.covariance + self.process_variance * np.eye(2)
            innovation = values["y"] - observation_vector @ state.beta
            innovation_var = observation_vector @ prediction_cov @ observation_vector.T + self.observation_variance
            kalman_gain = prediction_cov @ observation_vector.T / innovation_var
            state.beta = state.beta + kalman_gain * innovation
            state.covariance = prediction_cov - np.outer(kalman_gain, observation_vector) @ prediction_cov
            rows.append(
                {
                    "timestamp": timestamp,
                    "intercept": state.beta[0],
                    "hedge_ratio": state.beta[1],
                    "residual": innovation,
                }
            )

        return pd.DataFrame(rows).set_index("timestamp")

