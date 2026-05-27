from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.econometrics.johansen import JohansenCointegrationEngine
from src.econometrics.stationarity import StationarityTester
from src.spreads.spread import SpreadEngine


def hurst_exponent(series: pd.Series, max_lag: int = 64) -> float:
    """Estimate the Hurst exponent from log-log lagged difference scaling.

    Values below 0.5 are consistent with mean-reverting behavior, while values
    near or above 0.5 warn that a spread may behave more like a random walk.
    """
    clean = series.dropna().astype(float)
    if len(clean) < max_lag + 5:
        return float("nan")
    lags = np.arange(2, max_lag)
    tau = np.array([np.std(clean.diff(lag).dropna()) for lag in lags])
    valid = tau > 0
    if valid.sum() < 5:
        return float("nan")
    slope, _ = np.polyfit(np.log(lags[valid]), np.log(tau[valid]), 1)
    return float(slope)


@dataclass(frozen=True)
class ResidualDiagnostics:
    autocorr_1: float
    autocorr_5: float
    ljung_box_pvalue: float
    hurst: float
    skew: float
    kurtosis: float


class SpreadDiagnosticsEngine:
    """Residual diagnostics expected in a serious stat-arb research loop."""

    def residual_diagnostics(self, spread: pd.Series, ljung_lag: int = 10) -> ResidualDiagnostics:
        clean = spread.dropna().astype(float)
        if len(clean) < max(ljung_lag + 2, 30):
            return ResidualDiagnostics(np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)
        ljung = acorr_ljungbox(clean, lags=[ljung_lag], return_df=True)
        return ResidualDiagnostics(
            autocorr_1=float(clean.autocorr(1)),
            autocorr_5=float(clean.autocorr(5)),
            ljung_box_pvalue=float(ljung["lb_pvalue"].iloc[-1]),
            hurst=hurst_exponent(clean),
            skew=float(clean.skew()),
            kurtosis=float(clean.kurtosis()),
        )

    def rolling_half_life(self, spread: pd.Series, window: int, step: int = 1) -> pd.Series:
        rows: list[tuple[pd.Timestamp, float]] = []
        clean = spread.dropna().astype(float)
        for end in range(window, len(clean) + 1, step):
            timestamp = clean.index[end - 1]
            diagnostics = SpreadEngine.diagnostics(clean.iloc[end - window : end])
            rows.append((timestamp, diagnostics.half_life))
        return pd.Series(dict(rows), name="rolling_half_life")

    def rolling_adf_pvalue(self, spread: pd.Series, window: int, step: int = 1) -> pd.Series:
        tester = StationarityTester()
        rows: list[tuple[pd.Timestamp, float]] = []
        clean = spread.dropna().astype(float)
        for end in range(window, len(clean) + 1, step):
            timestamp = clean.index[end - 1]
            try:
                pvalue = tester.adf(clean.iloc[end - window : end]).pvalue
            except Exception:
                pvalue = np.nan
            rows.append((timestamp, pvalue))
        return pd.Series(dict(rows), name="rolling_adf_pvalue")


@dataclass(frozen=True)
class RollingJohansenResult:
    frame: pd.DataFrame
    beta_history: pd.DataFrame


class RollingJohansenMonitor:
    """Tracks cointegration rank and beta stability through time."""

    def __init__(
        self,
        window: int = 360,
        step: int = 24,
        engine: JohansenCointegrationEngine | None = None,
    ) -> None:
        self.window = window
        self.step = step
        self.engine = engine or JohansenCointegrationEngine(k_ar_diff=1)

    def fit(self, log_prices: pd.DataFrame) -> RollingJohansenResult:
        clean = log_prices.dropna().astype(float)
        diagnostics: list[dict[str, float | int | pd.Timestamp]] = []
        beta_rows: list[pd.Series] = []
        previous_beta: pd.Series | None = None

        for end in range(self.window, len(clean) + 1, self.step):
            timestamp = clean.index[end - 1]
            window_frame = clean.iloc[end - self.window : end]
            try:
                result = self.engine.fit(window_frame)
                beta = result.normalized_beta.iloc[:, 0].astype(float)
                beta = beta / max(float(beta.abs().sum()), 1e-12)
                beta.name = timestamp
                beta_rows.append(beta)
                beta_stability = self._cosine_similarity(previous_beta, beta)
                previous_beta = beta
                trace_margin = float(
                    result.trace_statistics.iloc[0] - result.trace_critical_values.iloc[0]["95%"]
                )
                diagnostics.append(
                    {
                        "timestamp": timestamp,
                        "cointegration_rank": int(result.rank),
                        "trace_margin_95": trace_margin,
                        "beta_stability": beta_stability,
                    }
                )
            except Exception:
                diagnostics.append(
                    {
                        "timestamp": timestamp,
                        "cointegration_rank": 0,
                        "trace_margin_95": np.nan,
                        "beta_stability": np.nan,
                    }
                )

        frame = pd.DataFrame(diagnostics).set_index("timestamp") if diagnostics else pd.DataFrame()
        beta_history = pd.DataFrame(beta_rows)
        return RollingJohansenResult(frame=frame, beta_history=beta_history)

    @staticmethod
    def _cosine_similarity(previous: pd.Series | None, current: pd.Series) -> float:
        if previous is None:
            return float("nan")
        aligned = pd.concat([previous.rename("previous"), current.rename("current")], axis=1).dropna()
        if aligned.empty:
            return float("nan")
        numerator = float(aligned["previous"] @ aligned["current"])
        denominator = float(np.linalg.norm(aligned["previous"]) * np.linalg.norm(aligned["current"]))
        if denominator <= 1e-12:
            return float("nan")
        return numerator / denominator

