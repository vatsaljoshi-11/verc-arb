from __future__ import annotations

import pandas as pd

from src.execution.simulator import ExecutionConfig, ExecutionSimulator
from src.signals.zscore import RollingZScoreSignalGenerator, SignalConfig


def test_execution_simulator_partial_fills_under_capacity() -> None:
    simulator = ExecutionSimulator(
        ExecutionConfig(
            max_participation_rate=0.001,
            daily_volume_usd={"BTCUSDT": 1_000_000},
            min_fill_ratio=0.10,
        )
    )
    report = simulator.rebalance(
        timestamp=pd.Timestamp("2024-01-01", tz="UTC"),
        current_weights=pd.Series({"BTCUSDT": 0.0}),
        target_weights=pd.Series({"BTCUSDT": 1.0}),
        equity=1_000_000,
        market_volatility=pd.Series({"BTCUSDT": 0.02}),
    )
    assert 0 < report.fill_ratio < 1
    assert report.unfilled_notional_usd > 0
    assert report.total_cost_usd > 0


def test_signal_generator_debounces_single_bar_threshold_touch() -> None:
    index = pd.date_range("2024-01-01", periods=80, freq="h", tz="UTC")
    spread = pd.Series([0.0] * 40 + [4.0] + [0.0] * 39, index=index)
    signals = RollingZScoreSignalGenerator(
        SignalConfig(zscore_window=20, entry_z=1.5, debounce_bars=2, cooldown_bars=5)
    ).generate(spread)
    assert not signals.trades["action"].str.startswith("enter").any()

