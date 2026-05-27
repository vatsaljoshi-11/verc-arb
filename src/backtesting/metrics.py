from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PerformanceSummary:
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    hit_rate: float
    turnover: float
    average_gross_exposure: float
    final_equity: float


class PerformanceMetrics:
    @staticmethod
    def summarize(
        equity: pd.Series,
        returns: pd.Series,
        turnover: pd.Series,
        gross_exposure: pd.Series,
        bars_per_year: int,
    ) -> PerformanceSummary:
        returns = returns.dropna()
        total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        years = max(len(returns) / bars_per_year, 1e-9)
        cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0)
        ann_vol = float(returns.std() * np.sqrt(bars_per_year))
        sharpe = float(returns.mean() / returns.std() * np.sqrt(bars_per_year)) if returns.std() > 0 else 0.0
        downside = returns.loc[returns < 0]
        sortino = float(returns.mean() / downside.std() * np.sqrt(bars_per_year)) if len(downside) > 1 and downside.std() > 0 else 0.0
        drawdown = PerformanceMetrics.drawdown(equity)
        hit_rate = float((returns > 0).mean()) if len(returns) else 0.0
        return PerformanceSummary(
            total_return=total_return,
            cagr=cagr,
            annual_volatility=ann_vol,
            sharpe=sharpe,
            sortino=sortino,
            max_drawdown=float(drawdown.min()),
            hit_rate=hit_rate,
            turnover=float(turnover.sum()),
            average_gross_exposure=float(gross_exposure.mean()),
            final_equity=float(equity.iloc[-1]),
        )

    @staticmethod
    def drawdown(equity: pd.Series) -> pd.Series:
        high_water = equity.cummax()
        return (equity / high_water - 1.0).rename("drawdown")

    @staticmethod
    def rolling_sharpe(returns: pd.Series, window: int, bars_per_year: int) -> pd.Series:
        mean = returns.rolling(window).mean()
        vol = returns.rolling(window).std()
        return (mean / vol.replace(0, np.nan) * np.sqrt(bars_per_year)).rename("rolling_sharpe")

