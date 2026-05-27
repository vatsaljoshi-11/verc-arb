from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtesting.metrics import PerformanceMetrics, PerformanceSummary
from src.execution.simulator import ExecutionReport, ExecutionSimulator
from src.optimization.portfolio import PortfolioConstraints, PortfolioOptimizer


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    bars_per_year: int = 365 * 24
    target_annual_vol: float = 0.16
    max_leverage: float = 1.20
    max_drawdown_kill: float = -0.18
    risk_window: int = 120
    var_confidence: float = 0.95


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    execution: pd.DataFrame
    risk: pd.DataFrame
    turnover: pd.Series
    gross_exposure: pd.Series
    drawdown: pd.Series
    rolling_sharpe: pd.Series
    rolling_var: pd.Series
    expected_shortfall: pd.Series
    summary: PerformanceSummary


class EventDrivenBacktester:
    """Portfolio-level event-driven simulator for target-weight strategies.

    Rebalances happen after the bar return is realized, so a signal computed from
    a close can only affect future PnL. That convention is simple, explicit, and
    avoids the common close-to-close lookahead error.
    """

    def __init__(
        self,
        config: BacktestConfig | None = None,
        execution: ExecutionSimulator | None = None,
    ) -> None:
        self.config = config or BacktestConfig()
        self.execution = execution or ExecutionSimulator()

    def run(self, prices: pd.DataFrame, target_weights: pd.DataFrame) -> BacktestResult:
        prices = prices.dropna().astype(float)
        simple_returns = prices.pct_change().fillna(0.0)
        target_weights = target_weights.reindex(simple_returns.index).ffill().fillna(0.0)
        target_weights = target_weights.reindex(columns=prices.columns).fillna(0.0)
        current_weights = pd.Series(0.0, index=target_weights.columns)
        equity = self.config.initial_capital

        asset_volatility = simple_returns.rolling(self.config.risk_window, min_periods=max(12, self.config.risk_window // 4)).std()
        bar_volume = self._default_bar_volume(prices.columns)

        equity_curve: list[tuple[pd.Timestamp, float]] = []
        strategy_returns: list[tuple[pd.Timestamp, float]] = []
        weights_rows: list[pd.Series] = []
        trade_rows: list[dict] = []
        execution_rows: list[dict] = []
        turnover_rows: list[tuple[pd.Timestamp, float]] = []
        gross_rows: list[tuple[pd.Timestamp, float]] = []
        risk_rows: list[dict] = []

        previous_equity = equity
        kill_switch_active = False
        realized_returns: list[float] = []

        for timestamp, asset_returns in simple_returns.iterrows():
            pnl_return = float(current_weights.reindex(asset_returns.index).fillna(0.0) @ asset_returns)
            equity *= 1.0 + pnl_return

            current_drawdown = self._current_drawdown(equity_curve, equity)
            if current_drawdown <= self.config.max_drawdown_kill:
                kill_switch_active = True

            target = target_weights.loc[timestamp].copy()
            risk_scale = self._risk_scale(pd.Series(realized_returns), current_weights)
            target = self._apply_portfolio_risk_controls(target, risk_scale, kill_switch_active)

            if (target - current_weights.reindex(target.index).fillna(0.0)).abs().sum() > 1e-8:
                report = self.execution.rebalance(
                    timestamp=timestamp,
                    current_weights=current_weights,
                    target_weights=target,
                    equity=equity,
                    market_volatility=asset_volatility.loc[timestamp],
                    bar_volume_usd=bar_volume,
                )
                equity = max(equity - report.total_cost_usd, 1e-9)
                current_weights = report.fill_weights.reindex(target_weights.columns).fillna(0.0)
                row = self._report_to_row(report, equity)
                trade_rows.append(row)
                execution_rows.append(row)
                turnover_rows.append((timestamp, report.turnover_usd / max(equity, 1e-12)))
            else:
                turnover_rows.append((timestamp, 0.0))

            strategy_return = equity / previous_equity - 1.0
            previous_equity = equity
            realized_returns.append(strategy_return)
            equity_curve.append((timestamp, equity))
            strategy_returns.append((timestamp, strategy_return))
            weights_rows.append(current_weights.rename(timestamp))
            gross_rows.append((timestamp, current_weights.abs().sum()))
            risk_rows.append(
                {
                    "timestamp": timestamp,
                    "risk_scale": risk_scale,
                    "kill_switch_active": kill_switch_active,
                    "gross_exposure": float(current_weights.abs().sum()),
                    "net_exposure": float(current_weights.sum()),
                    "drawdown": current_drawdown,
                }
            )

        equity_series = pd.Series(dict(equity_curve), name="equity")
        returns_series = pd.Series(dict(strategy_returns), name="strategy_return")
        weights = pd.DataFrame(weights_rows).fillna(0.0)
        trades = pd.DataFrame(trade_rows)
        execution = pd.DataFrame(execution_rows)
        turnover = pd.Series(dict(turnover_rows), name="turnover")
        gross = pd.Series(dict(gross_rows), name="gross_exposure")
        risk = pd.DataFrame(risk_rows).set_index("timestamp")
        drawdown = PerformanceMetrics.drawdown(equity_series)
        rolling_sharpe = PerformanceMetrics.rolling_sharpe(
            returns_series,
            window=min(252, max(24, len(returns_series) // 10)),
            bars_per_year=self.config.bars_per_year,
        )
        rolling_var = self.rolling_var(returns_series, self.config.risk_window, self.config.var_confidence)
        expected_shortfall = self.expected_shortfall(returns_series, self.config.risk_window, self.config.var_confidence)
        summary = PerformanceMetrics.summarize(equity_series, returns_series, turnover, gross, self.config.bars_per_year)
        return BacktestResult(
            equity=equity_series,
            returns=returns_series,
            weights=weights,
            trades=trades,
            execution=execution,
            risk=risk,
            turnover=turnover,
            gross_exposure=gross,
            drawdown=drawdown,
            rolling_sharpe=rolling_sharpe,
            rolling_var=rolling_var,
            expected_shortfall=expected_shortfall,
            summary=summary,
        )

    @staticmethod
    def target_weights_from_signal(
        signal_positions: pd.Series,
        spread_weights: pd.Series,
        constraints: PortfolioConstraints | None = None,
        target_gross: float = 0.45,
        zscore: pd.Series | None = None,
        entry_threshold: pd.Series | None = None,
    ) -> pd.DataFrame:
        optimizer = PortfolioOptimizer(constraints)
        rows = []
        for timestamp, position in signal_positions.items():
            gross = target_gross
            if zscore is not None and entry_threshold is not None:
                threshold = float(entry_threshold.reindex([timestamp]).iloc[0])
                z = abs(float(zscore.reindex([timestamp]).iloc[0]))
                if np.isfinite(z) and np.isfinite(threshold) and threshold > 0:
                    gross = target_gross * float(np.clip(z / (threshold * 1.75), 0.25, 1.0))
            row = optimizer.spread_target_weights(spread_weights, float(position), target_gross=gross)
            row.name = timestamp
            rows.append(row)
        return pd.DataFrame(rows).fillna(0.0)

    @staticmethod
    def rolling_var(returns: pd.Series, window: int, confidence: float) -> pd.Series:
        alpha = 1.0 - confidence
        return returns.rolling(window, min_periods=max(12, window // 4)).quantile(alpha).rename("rolling_var")

    @staticmethod
    def expected_shortfall(returns: pd.Series, window: int, confidence: float) -> pd.Series:
        alpha = 1.0 - confidence

        def _es(values: np.ndarray) -> float:
            if len(values) == 0:
                return np.nan
            cutoff = np.nanquantile(values, alpha)
            tail = values[values <= cutoff]
            return float(np.nanmean(tail)) if len(tail) else np.nan

        return returns.rolling(window, min_periods=max(12, window // 4)).apply(_es, raw=True).rename("expected_shortfall")

    def _risk_scale(self, realized_returns: pd.Series, current_weights: pd.Series) -> float:
        if len(realized_returns) < max(12, self.config.risk_window // 4):
            return 1.0
        realized_vol = float(realized_returns.tail(self.config.risk_window).std() * np.sqrt(self.config.bars_per_year))
        if not np.isfinite(realized_vol) or realized_vol <= 1e-12:
            return 1.0
        gross = float(current_weights.abs().sum())
        leverage_penalty = min(1.0, self.config.max_leverage / max(gross, 1e-12))
        return float(np.clip(self.config.target_annual_vol / realized_vol, 0.15, 1.0) * leverage_penalty)

    def _apply_portfolio_risk_controls(self, target: pd.Series, risk_scale: float, kill_switch_active: bool) -> pd.Series:
        if kill_switch_active:
            return pd.Series(0.0, index=target.index)
        scaled = target * risk_scale
        gross = float(scaled.abs().sum())
        if gross > self.config.max_leverage:
            scaled *= self.config.max_leverage / gross
        return scaled

    def _default_bar_volume(self, assets: pd.Index) -> pd.Series:
        daily = self.execution.config.daily_volume_usd
        if daily is None:
            return pd.Series(500_000_000.0 / 24.0, index=assets)
        return pd.Series(daily).reindex(assets).fillna(500_000_000.0) * self.execution.config.bar_volume_fraction_of_daily

    @staticmethod
    def _current_drawdown(equity_curve: list[tuple[pd.Timestamp, float]], equity: float) -> float:
        if not equity_curve:
            return 0.0
        high_water = max(value for _, value in equity_curve)
        return float(equity / max(high_water, 1e-12) - 1.0)

    @staticmethod
    def _report_to_row(report: ExecutionReport, equity_after_cost: float) -> dict:
        return {
            "timestamp": report.timestamp,
            "desired_turnover_usd": report.desired_turnover_usd,
            "turnover_usd": report.turnover_usd,
            "unfilled_notional_usd": report.unfilled_notional_usd,
            "maker_fee_usd": report.maker_fee_usd,
            "taker_fee_usd": report.taker_fee_usd,
            "spread_cost_usd": report.spread_cost_usd,
            "slippage_usd": report.slippage_usd,
            "impact_usd": report.impact_usd,
            "latency_cost_usd": report.latency_cost_usd,
            "total_cost_usd": report.total_cost_usd,
            "fill_ratio": report.fill_ratio,
            "participation_rate": report.participation_rate,
            "equity_after_cost": equity_after_cost,
            "gross_exposure": float(report.fill_weights.abs().sum()),
        }

