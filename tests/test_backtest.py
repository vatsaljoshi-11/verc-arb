from __future__ import annotations

from src.research.pipeline import run_offline_vecm_research


def test_offline_pipeline_produces_backtest_outputs() -> None:
    artifacts = run_offline_vecm_research(n_bars=800, rolling_window=72, seed=123)
    assert artifacts.backtest.equity.iloc[-1] > 0
    assert len(artifacts.signals.frame) > 0
    assert set(artifacts.target_weights.columns) == set(artifacts.prices.columns)
    assert artifacts.backtest.summary.average_gross_exposure >= 0

