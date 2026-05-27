from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from statsmodels.tsa.vector_ar.vecm import VECM

from src.econometrics.johansen import JohansenCointegrationEngine


@dataclass(frozen=True)
class VECMFitResult:
    alpha: pd.DataFrame
    beta: pd.DataFrame
    gamma: list[pd.DataFrame]
    coint_rank: int
    k_ar_diff: int
    deterministic: str
    columns: list[str]

    def spread_matrix(self, log_prices: pd.DataFrame) -> pd.DataFrame:
        return log_prices[self.columns] @ self.beta

    def equilibrium_error(self, latest_log_price: pd.Series) -> pd.Series:
        return latest_log_price[self.columns] @ self.beta

    def one_step_error_correction(self, latest_log_price: pd.Series) -> pd.Series:
        """Expected error-correction drift alpha * beta' * y(t-1).

        VECM decomposes price dynamics as:
            Δy_t = αβ'y_{t-1} + Γ_1Δy_{t-1} + ... + ε_t

        β'y is the stationary equilibrium error; α describes which assets adjust
        when that error is non-zero. This is richer than a static regression hedge
        because it estimates both equilibrium relationships and adjustment speeds.
        """
        error = self.equilibrium_error(latest_log_price)
        correction = self.alpha.to_numpy() @ error.to_numpy()
        return pd.Series(correction, index=self.columns, name="error_correction")


class VECMEngine:
    """Vector Error Correction Model estimator."""

    def __init__(
        self,
        k_ar_diff: int = 1,
        coint_rank: int | None = None,
        deterministic: str = "ci",
        johansen: JohansenCointegrationEngine | None = None,
    ) -> None:
        self.k_ar_diff = k_ar_diff
        self.coint_rank = coint_rank
        self.deterministic = deterministic
        self.johansen = johansen or JohansenCointegrationEngine(k_ar_diff=k_ar_diff)

    def fit(self, log_prices: pd.DataFrame) -> VECMFitResult:
        clean = log_prices.dropna().astype(float)
        rank = self.coint_rank
        if rank is None:
            rank = max(1, min(self.johansen.fit(clean).rank, clean.shape[1] - 1))

        model = VECM(clean, k_ar_diff=self.k_ar_diff, coint_rank=rank, deterministic=self.deterministic)
        fitted = model.fit()

        columns = list(clean.columns)
        beta = pd.DataFrame(fitted.beta, index=columns, columns=[f"coint_{i + 1}" for i in range(rank)])
        alpha = pd.DataFrame(fitted.alpha, index=columns, columns=beta.columns)
        gamma = [
            pd.DataFrame(
                fitted.gamma[:, i * len(columns) : (i + 1) * len(columns)],
                index=columns,
                columns=columns,
            )
            for i in range(self.k_ar_diff)
        ]

        return VECMFitResult(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            coint_rank=rank,
            k_ar_diff=self.k_ar_diff,
            deterministic=self.deterministic,
            columns=columns,
        )


@dataclass(frozen=True)
class RollingVECMResult:
    betas: pd.DataFrame
    ranks: pd.Series
    spreads: pd.DataFrame
    corrections: pd.DataFrame


class RollingVECM:
    """Rolling recalibration wrapper for adaptive equilibrium estimates."""

    def __init__(self, window: int, step: int = 24, engine: VECMEngine | None = None) -> None:
        if window <= 10:
            raise ValueError("Rolling VECM window is too small for stable estimation")
        self.window = window
        self.step = step
        self.engine = engine or VECMEngine()

    def fit(self, log_prices: pd.DataFrame, beta_column: str = "coint_1") -> RollingVECMResult:
        clean = log_prices.dropna().astype(float)
        beta_rows: list[pd.Series] = []
        rank_rows: list[tuple[pd.Timestamp, int]] = []
        spread_rows: list[tuple[pd.Timestamp, float]] = []
        correction_rows: list[pd.Series] = []
        previous_beta: pd.Series | None = None

        for end in range(self.window, len(clean), self.step):
            window_frame = clean.iloc[end - self.window : end]
            timestamp = clean.index[end - 1]
            try:
                fit = self.engine.fit(window_frame)
            except Exception:
                continue

            beta = fit.beta[beta_column].astype(float)
            if previous_beta is not None:
                aligned = pd.concat([previous_beta.rename("previous"), beta.rename("current")], axis=1).dropna()
                if not aligned.empty and float(aligned["previous"] @ aligned["current"]) < 0:
                    beta = -beta
            beta = beta / max(float(beta.abs().sum()), 1e-12)
            previous_beta = beta
            beta = beta.rename(timestamp)
            beta_rows.append(beta)
            rank_rows.append((timestamp, fit.coint_rank))
            spread_rows.append((timestamp, float(window_frame.iloc[-1] @ beta)))
            correction_rows.append(fit.one_step_error_correction(window_frame.iloc[-1]).rename(timestamp))

        betas = pd.DataFrame(beta_rows)
        ranks = pd.Series(dict(rank_rows), name="cointegration_rank").sort_index()
        spreads = pd.Series(dict(spread_rows), name="rolling_vecm_spread").to_frame()
        corrections = pd.DataFrame(correction_rows)
        return RollingVECMResult(betas=betas, ranks=ranks, spreads=spreads, corrections=corrections)


def align_beta_sign(beta: pd.Series, anchor: str | None = None) -> pd.Series:
    """Make beta sign deterministic for cleaner reporting and rolling plots."""
    if anchor is None:
        anchor = beta.abs().idxmax()
    return -beta if beta.loc[anchor] < 0 else beta
