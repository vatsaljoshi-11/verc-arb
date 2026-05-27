from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


@dataclass(frozen=True)
class PCAStatArbResult:
    factor_returns: pd.DataFrame
    residual_returns: pd.DataFrame
    eigenportfolios: pd.DataFrame
    explained_variance: pd.Series


class PCAStatArbResearch:
    """PCA residualization and eigenportfolio construction for relative value."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, returns: pd.DataFrame) -> PCAStatArbResult:
        clean = returns.dropna().astype(float)
        standardized = (clean - clean.mean()) / clean.std().replace(0, np.nan)
        standardized = standardized.dropna()
        pca = PCA(n_components=self.n_components).fit(standardized)
        factor_values = pca.transform(standardized)
        reconstructed = pca.inverse_transform(factor_values)
        residual = standardized - reconstructed
        factor_returns = pd.DataFrame(
            factor_values,
            index=standardized.index,
            columns=[f"factor_{i + 1}" for i in range(self.n_components)],
        )
        eigenportfolios = pd.DataFrame(
            pca.components_.T,
            index=standardized.columns,
            columns=factor_returns.columns,
        )
        explained = pd.Series(pca.explained_variance_ratio_, index=factor_returns.columns, name="explained_variance")
        return PCAStatArbResult(factor_returns, residual, eigenportfolios, explained)


@dataclass(frozen=True)
class BayesianSpreadPosterior:
    mean: float
    variance: float
    credible_interval_95: tuple[float, float]


class BayesianSpreadEstimator:
    """Conjugate normal approximation for spread equilibrium uncertainty."""

    def estimate(self, spread: pd.Series, prior_mean: float = 0.0, prior_variance: float = 1.0) -> BayesianSpreadPosterior:
        clean = spread.dropna().astype(float)
        sample_var = float(clean.var())
        if sample_var <= 0 or len(clean) == 0:
            return BayesianSpreadPosterior(prior_mean, prior_variance, (prior_mean - 1.96, prior_mean + 1.96))
        precision = 1.0 / prior_variance + len(clean) / sample_var
        posterior_variance = 1.0 / precision
        posterior_mean = posterior_variance * (prior_mean / prior_variance + len(clean) * float(clean.mean()) / sample_var)
        radius = 1.96 * np.sqrt(posterior_variance)
        return BayesianSpreadPosterior(float(posterior_mean), float(posterior_variance), (float(posterior_mean - radius), float(posterior_mean + radius)))


@dataclass(frozen=True)
class MarkovRegimeResult:
    regimes: pd.Series
    transition_matrix: pd.DataFrame
    state_means: pd.DataFrame


class HiddenMarkovRegimeModel:
    """Gaussian state model with empirical Markov transitions.

    This is deliberately dependency-light: GaussianMixture estimates latent
    states and the transition matrix is inferred from sequential labels. The
    interface can later be swapped for hmmlearn or a custom Baum-Welch estimator.
    """

    def __init__(self, n_states: int = 3, random_state: int = 42) -> None:
        self.n_states = n_states
        self.random_state = random_state

    def fit(self, features: pd.DataFrame) -> MarkovRegimeResult:
        clean = features.dropna().astype(float)
        model = GaussianMixture(n_components=self.n_states, covariance_type="full", random_state=self.random_state)
        labels = model.fit_predict(clean)
        regimes = pd.Series(labels, index=clean.index, name="regime")
        transition = np.zeros((self.n_states, self.n_states))
        for prev, nxt in zip(labels[:-1], labels[1:], strict=False):
            transition[prev, nxt] += 1
        transition = transition / np.maximum(transition.sum(axis=1, keepdims=True), 1.0)
        transition_matrix = pd.DataFrame(
            transition,
            index=[f"state_{i}" for i in range(self.n_states)],
            columns=[f"state_{i}" for i in range(self.n_states)],
        )
        state_means = clean.assign(regime=labels).groupby("regime").mean()
        return MarkovRegimeResult(regimes=regimes, transition_matrix=transition_matrix, state_means=state_means)


class DynamicFactorModel:
    """Rolling PCA factors as a pragmatic dynamic factor model prototype."""

    def __init__(self, n_factors: int = 2, window: int = 252) -> None:
        self.n_factors = n_factors
        self.window = window

    def rolling_factor_exposure(self, returns: pd.DataFrame) -> pd.DataFrame:
        clean = returns.dropna().astype(float)
        rows = []
        for end in range(self.window, len(clean) + 1):
            window_frame = clean.iloc[end - self.window : end]
            pca = PCA(n_components=self.n_factors).fit(window_frame)
            row = pd.Series(pca.components_[0], index=clean.columns, name=clean.index[end - 1])
            rows.append(row)
        return pd.DataFrame(rows)


class ReinforcementLearningExecutionScheduler:
    """Deterministic baseline interface for future RL execution scheduling."""

    def schedule(self, parent_order_notional: float, horizon_bars: int, urgency: float = 0.5) -> pd.Series:
        if horizon_bars <= 0:
            raise ValueError("horizon_bars must be positive")
        urgency = float(np.clip(urgency, 0.0, 1.0))
        grid = np.linspace(0, 1, horizon_bars)
        weights = np.exp(-urgency * 3.0 * grid)
        weights = weights / weights.sum()
        return pd.Series(parent_order_notional * weights, name="child_order_notional")

