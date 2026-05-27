from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass(frozen=True)
class ADFResult:
    statistic: float
    pvalue: float
    used_lags: int
    nobs: int
    critical_values: dict[str, float]
    is_stationary: bool


class StationarityTester:
    """Augmented Dickey-Fuller stationarity diagnostics."""

    def __init__(self, alpha: float = 0.05) -> None:
        self.alpha = alpha

    def adf(self, series: pd.Series, regression: str = "c", autolag: str = "AIC") -> ADFResult:
        clean = series.dropna().astype(float)
        if clean.nunique() <= 1:
            raise ValueError("ADF test requires a non-constant series")
        statistic, pvalue, used_lags, nobs, critical_values, *_ = adfuller(
            clean,
            regression=regression,
            autolag=autolag,
        )
        return ADFResult(
            statistic=float(statistic),
            pvalue=float(pvalue),
            used_lags=int(used_lags),
            nobs=int(nobs),
            critical_values={key: float(value) for key, value in critical_values.items()},
            is_stationary=bool(pvalue < self.alpha),
        )

    def batch_adf(self, frame: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for column in frame.columns:
            result = self.adf(frame[column])
            rows.append(
                {
                    "series": column,
                    "statistic": result.statistic,
                    "pvalue": result.pvalue,
                    "used_lags": result.used_lags,
                    "nobs": result.nobs,
                    "is_stationary": result.is_stationary,
                }
            )
        return pd.DataFrame(rows).set_index("series")

