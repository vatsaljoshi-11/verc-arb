from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.backtesting.engine import BacktestConfig, BacktestResult, EventDrivenBacktester
from src.econometrics.diagnostics import (
    ResidualDiagnostics,
    RollingJohansenMonitor,
    RollingJohansenResult,
    SpreadDiagnosticsEngine,
)
from src.econometrics.johansen import JohansenCointegrationEngine, JohansenResult
from src.econometrics.stationarity import StationarityTester
from src.econometrics.vecm import RollingVECM, RollingVECMResult, VECMEngine, VECMFitResult, align_beta_sign
from src.execution.simulator import ExecutionConfig, ExecutionSimulator
from src.optimization.portfolio import PortfolioConstraints, PortfolioOptimizer
from src.preprocessing.transforms import MarketDataPreprocessor, synthetic_cointegrated_prices
from src.research.validation import ValidationReport, WalkForwardConfig, WalkForwardValidator, parameter_sensitivity
from src.signals.regime import MarketRegimeDetector, RegimeResult
from src.signals.zscore import RollingZScoreSignalGenerator, SignalConfig, SignalResult
from src.spreads.hedge import KalmanHedgeRatioEngine, RollingHedgeRatioEngine
from src.spreads.spread import SpreadEngine, SpreadResult


@dataclass(frozen=True)
class ResearchArtifacts:
    prices: pd.DataFrame
    log_prices: pd.DataFrame
    returns: pd.DataFrame
    adf_prices: pd.DataFrame
    adf_returns: pd.DataFrame
    johansen: JohansenResult
    vecm: VECMFitResult
    rolling_vecm: RollingVECMResult
    rolling_johansen: RollingJohansenResult
    spread: SpreadResult
    residual_diagnostics: ResidualDiagnostics
    rolling_adf_pvalue: pd.Series
    rolling_half_life: pd.Series
    rolling_hedge_ratios: pd.DataFrame
    kalman_hedge: pd.DataFrame
    regimes: RegimeResult
    signals: SignalResult
    target_weights: pd.DataFrame
    backtest: BacktestResult
    validation: ValidationReport | None


def run_offline_vecm_research(
    n_bars: int = 1500,
    seed: int = 42,
    rolling_window: int = 96,
    entry_z: float = 2.25,
    exit_z: float = 0.25,
    initial_capital: float = 1_000_000.0,
    bars_per_year: int = 365 * 24,
    include_validation: bool = True,
) -> ResearchArtifacts:
    """End-to-end offline pipeline used by CLI, tests, and dashboard."""
    prices = synthetic_cointegrated_prices(n=n_bars, seed=seed)
    artifacts = run_vecm_research_on_prices(
        prices=prices,
        rolling_window=rolling_window,
        entry_z=entry_z,
        exit_z=exit_z,
        initial_capital=initial_capital,
        bars_per_year=bars_per_year,
        include_validation=False,
    )
    if not include_validation:
        return artifacts

    validation = _run_validation(prices, rolling_window, entry_z, exit_z, initial_capital, bars_per_year)
    return ResearchArtifacts(**{**artifacts.__dict__, "validation": validation})


def run_vecm_research_on_prices(
    prices: pd.DataFrame,
    rolling_window: int = 96,
    entry_z: float = 2.25,
    exit_z: float = 0.25,
    initial_capital: float = 1_000_000.0,
    bars_per_year: int = 365 * 24,
    include_validation: bool = False,
) -> ResearchArtifacts:
    preprocessor = MarketDataPreprocessor()
    prices = prices.dropna().astype(float)
    log_prices = preprocessor.log_prices(prices)
    returns = preprocessor.log_returns(prices)

    stationarity = StationarityTester()
    adf_prices = stationarity.batch_adf(log_prices)
    adf_returns = stationarity.batch_adf(returns)

    johansen_engine = JohansenCointegrationEngine(k_ar_diff=1, significance=0.05)
    johansen = johansen_engine.fit(log_prices)
    rank = max(1, min(johansen.rank, len(prices.columns) - 1))
    vecm = VECMEngine(k_ar_diff=1, coint_rank=rank).fit(log_prices)
    beta = align_beta_sign(vecm.beta.iloc[:, 0])

    diagnostic_window = max(rolling_window * 3, 240)
    diagnostic_step = max(12, rolling_window // 2)
    vecm_window = min(max(360, rolling_window * 4), max(120, len(log_prices) // 2))
    rolling_vecm = RollingVECM(
        window=vecm_window,
        step=diagnostic_step,
        engine=VECMEngine(k_ar_diff=1, coint_rank=rank),
    ).fit(log_prices)
    if not rolling_vecm.betas.empty:
        beta_history = rolling_vecm.betas.reindex(log_prices.index).ffill().dropna()
        adaptive_spread = (log_prices.reindex(beta_history.index) * beta_history).sum(axis=1).dropna()
        spread = SpreadResult(
            spread=adaptive_spread.rename("adaptive_vecm_spread"),
            weights=beta_history.iloc[-1].rename("adaptive_beta"),
            diagnostics=SpreadEngine.diagnostics(adaptive_spread),
        )
    else:
        spread = SpreadEngine.from_beta(log_prices, beta, name="vecm_equilibrium_spread")

    diagnostics_engine = SpreadDiagnosticsEngine()
    residual_diagnostics = diagnostics_engine.residual_diagnostics(spread.spread)
    rolling_half_life = diagnostics_engine.rolling_half_life(spread.spread, window=min(diagnostic_window, max(60, len(spread.spread) // 2)), step=diagnostic_step)
    rolling_adf_pvalue = diagnostics_engine.rolling_adf_pvalue(spread.spread, window=min(diagnostic_window, max(60, len(spread.spread) // 2)), step=diagnostic_step)

    rolling_johansen = RollingJohansenMonitor(
        window=min(max(360, rolling_window * 4), max(120, len(log_prices) // 2)),
        step=diagnostic_step,
        engine=johansen_engine,
    ).fit(log_prices)
    target_asset = prices.columns[0]
    hedge_assets = list(prices.columns[1:])
    rolling_hedge_ratios = RollingHedgeRatioEngine(window=min(max(240, rolling_window * 3), max(80, len(log_prices) // 2)), step=diagnostic_step).fit(
        log_prices,
        target=target_asset,
        hedge_assets=hedge_assets,
    )
    kalman_hedge = KalmanHedgeRatioEngine(process_variance=5e-5, observation_variance=2e-3).fit_pair(
        log_prices[target_asset],
        log_prices[prices.columns[1]],
    )

    regimes = MarketRegimeDetector().detect(
        returns,
        spread.spread,
        cointegration_health=rolling_johansen.frame,
        rolling_adf_pvalue=rolling_adf_pvalue,
        rolling_half_life=rolling_half_life,
    )
    signals = RollingZScoreSignalGenerator(
        SignalConfig(
            zscore_window=rolling_window,
            entry_z=entry_z,
            exit_z=exit_z,
            cooldown_bars=max(8, rolling_window // 8),
            debounce_bars=2,
            min_holding_bars=max(6, rolling_window // 12),
            max_holding_bars=max(rolling_window, 48),
        )
    ).generate(spread.spread, tradable_mask=regimes.tradable_mask)

    target_weights = _dynamic_target_weights(
        signals.frame,
        spread.weights,
        rolling_vecm.betas,
        constraints=PortfolioConstraints(max_leverage=0.85, max_position_weight=0.28),
        target_gross=0.42,
    )

    execution = ExecutionSimulator(
        ExecutionConfig(
            daily_volume_usd={
                "BTCUSDT": 12_000_000_000,
                "ETHUSDT": 7_000_000_000,
                "SOLUSDT": 1_600_000_000,
                "BNBUSDT": 650_000_000,
                "XRPUSDT": 1_200_000_000,
            }
        )
    )
    backtest = EventDrivenBacktester(
        BacktestConfig(
            initial_capital=initial_capital,
            bars_per_year=bars_per_year,
            target_annual_vol=0.14,
            max_leverage=0.85,
            max_drawdown_kill=-0.18,
            risk_window=max(rolling_window, 96),
        ),
        execution=execution,
    ).run(prices, target_weights)

    validation = _run_validation(prices, rolling_window, entry_z, exit_z, initial_capital, bars_per_year) if include_validation else None

    return ResearchArtifacts(
        prices=prices,
        log_prices=log_prices,
        returns=returns,
        adf_prices=adf_prices,
        adf_returns=adf_returns,
        johansen=johansen,
        vecm=vecm,
        rolling_vecm=rolling_vecm,
        rolling_johansen=rolling_johansen,
        spread=spread,
        residual_diagnostics=residual_diagnostics,
        rolling_adf_pvalue=rolling_adf_pvalue,
        rolling_half_life=rolling_half_life,
        rolling_hedge_ratios=rolling_hedge_ratios,
        kalman_hedge=kalman_hedge,
        regimes=regimes,
        signals=signals,
        target_weights=target_weights,
        backtest=backtest,
        validation=validation,
    )


def _run_validation(
    prices: pd.DataFrame,
    rolling_window: int,
    entry_z: float,
    exit_z: float,
    initial_capital: float,
    bars_per_year: int,
) -> ValidationReport:
    def metrics_for_params(z_window: int, threshold: float) -> dict[str, float]:
        artifacts = run_vecm_research_on_prices(
            prices=prices,
            rolling_window=z_window,
            entry_z=threshold,
            exit_z=exit_z,
            initial_capital=initial_capital,
            bars_per_year=bars_per_year,
            include_validation=False,
        )
        summary = artifacts.backtest.summary
        return {
            "sharpe": summary.sharpe,
            "total_return": summary.total_return,
            "max_drawdown": summary.max_drawdown,
            "turnover": summary.turnover,
        }

    validator = WalkForwardValidator(
        WalkForwardConfig(
            train_window=min(max(600, rolling_window * 6), max(300, len(prices) // 2)),
            test_window=min(max(180, rolling_window * 2), max(120, len(prices) // 4)),
            step=min(max(180, rolling_window * 2), max(120, len(prices) // 4)),
        )
    )
    walk_rows = []
    for fold, (train_idx, test_idx) in enumerate(validator.splits(prices.index), start=1):
        combined_idx = train_idx.append(test_idx)
        artifacts = run_vecm_research_on_prices(
            prices=prices.loc[combined_idx],
            rolling_window=rolling_window,
            entry_z=entry_z,
            exit_z=exit_z,
            initial_capital=initial_capital,
            bars_per_year=bars_per_year,
            include_validation=False,
        )
        train_metrics = _period_metrics(
            artifacts.backtest.returns.reindex(train_idx).dropna(),
            artifacts.backtest.turnover.reindex(train_idx).fillna(0.0),
            bars_per_year,
        )
        test_metrics = _period_metrics(
            artifacts.backtest.returns.reindex(test_idx).dropna(),
            artifacts.backtest.turnover.reindex(test_idx).fillna(0.0),
            bars_per_year,
        )
        walk_rows.append(
            {
                "fold": fold,
                "train_start": train_idx[0],
                "train_end": train_idx[-1],
                "test_start": test_idx[0],
                "test_end": test_idx[-1],
                "train_sharpe": train_metrics["sharpe"],
                "test_sharpe": test_metrics["sharpe"],
                "train_return": train_metrics["total_return"],
                "test_return": test_metrics["total_return"],
                "test_max_drawdown": test_metrics["max_drawdown"],
                "test_turnover": test_metrics["turnover"],
            }
        )
    walk_forward = pd.DataFrame(walk_rows)

    grid = [
        (max(48, rolling_window - 24), max(1.75, entry_z - 0.25)),
        (rolling_window, entry_z),
        (rolling_window + 24, entry_z),
        (rolling_window, entry_z + 0.25),
    ]
    sensitivity = parameter_sensitivity(grid, metrics_for_params)
    return ValidationReport(walk_forward=walk_forward, sensitivity=sensitivity)


def _period_metrics(returns: pd.Series, turnover: pd.Series, bars_per_year: int) -> dict[str, float]:
    returns = returns.dropna()
    if returns.empty:
        return {"sharpe": float("nan"), "total_return": float("nan"), "max_drawdown": float("nan"), "turnover": float("nan")}
    total_return = float((1.0 + returns).prod() - 1.0)
    vol = float(returns.std())
    sharpe = float(returns.mean() / vol * (bars_per_year ** 0.5)) if vol > 1e-12 else 0.0
    equity = (1.0 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1.0
    return {
        "sharpe": sharpe,
        "total_return": total_return,
        "max_drawdown": float(drawdown.min()),
        "turnover": float(turnover.sum()),
    }


def _dynamic_target_weights(
    signal_frame: pd.DataFrame,
    static_weights: pd.Series,
    beta_history: pd.DataFrame,
    constraints: PortfolioConstraints,
    target_gross: float,
) -> pd.DataFrame:
    optimizer = PortfolioOptimizer(constraints)
    beta_by_time = beta_history.reindex(signal_frame.index).ffill() if not beta_history.empty else pd.DataFrame()
    rows = []
    for timestamp, row in signal_frame.iterrows():
        spread_weights = beta_by_time.loc[timestamp].dropna() if not beta_by_time.empty and timestamp in beta_by_time.index else static_weights
        threshold = float(row.get("entry_threshold", float("nan")))
        z = abs(float(row.get("zscore", float("nan"))))
        gross = target_gross
        if pd.notna(z) and pd.notna(threshold) and threshold > 0:
            gross *= float(min(max(z / (threshold * 1.75), 0.25), 1.0))
        weights = optimizer.spread_target_weights(spread_weights, float(row["position"]), target_gross=gross)
        weights.name = timestamp
        rows.append(weights)
    return pd.DataFrame(rows).reindex(columns=static_weights.index).fillna(0.0)
