from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import coint_johansen


SIGNIFICANCE_TO_COLUMN = {0.10: 0, 0.05: 1, 0.01: 2}


@dataclass(frozen=True)
class JohansenResult:
    rank: int
    trace_statistics: pd.Series
    trace_critical_values: pd.DataFrame
    eigen_statistics: pd.Series
    eigen_critical_values: pd.DataFrame
    eigenvectors: pd.DataFrame
    normalized_beta: pd.DataFrame


class JohansenCointegrationEngine:
    """Johansen trace/eigenvalue tests for multivariate cointegration.

    Correlation measures short-horizon co-movement in returns; cointegration asks
    whether non-stationary price levels share one or more stationary equilibrium
    errors. That is the object a mean-reversion strategy trades: not "asset A
    went up with asset B", but "a linear combination of price levels deviated
    from a statistically stable long-run relation."
    """

    def __init__(self, det_order: int = 0, k_ar_diff: int = 1, significance: float = 0.05) -> None:
        if significance not in SIGNIFICANCE_TO_COLUMN:
            raise ValueError("significance must be one of 0.10, 0.05, 0.01")
        self.det_order = det_order
        self.k_ar_diff = k_ar_diff
        self.significance = significance

    def fit(self, log_prices: pd.DataFrame) -> JohansenResult:
        clean = log_prices.dropna().astype(float)
        if clean.shape[1] < 2:
            raise ValueError("Johansen test requires at least two assets")
        raw = coint_johansen(clean, det_order=self.det_order, k_ar_diff=self.k_ar_diff)
        columns = ["90%", "95%", "99%"]
        index = [f"r <= {i}" for i in range(clean.shape[1])]

        trace_stats = pd.Series(raw.lr1, index=index, name="trace_statistic")
        trace_cv = pd.DataFrame(raw.cvt, index=index, columns=columns)
        eigen_stats = pd.Series(raw.lr2, index=index, name="max_eigen_statistic")
        eigen_cv = pd.DataFrame(raw.cvm, index=index, columns=columns)

        cv_column = SIGNIFICANCE_TO_COLUMN[self.significance]
        rank = int(np.sum(raw.lr1 > raw.cvt[:, cv_column]))
        eigenvectors = pd.DataFrame(raw.evec, index=clean.columns, columns=[f"beta_{i + 1}" for i in range(clean.shape[1])])
        normalized_beta = self._normalize_beta(eigenvectors)

        return JohansenResult(
            rank=rank,
            trace_statistics=trace_stats,
            trace_critical_values=trace_cv,
            eigen_statistics=eigen_stats,
            eigen_critical_values=eigen_cv,
            eigenvectors=eigenvectors,
            normalized_beta=normalized_beta,
        )

    @staticmethod
    def _normalize_beta(eigenvectors: pd.DataFrame) -> pd.DataFrame:
        beta = eigenvectors.copy()
        for column in beta.columns:
            pivot = beta[column].iloc[np.argmax(np.abs(beta[column].to_numpy()))]
            if not np.isclose(pivot, 0.0):
                beta[column] = beta[column] / pivot
        return beta

