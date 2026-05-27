from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegimeConfig:
    volatility_window: int = 96
    high_vol_quantile: float = 0.90
    trend_window: int = 168
    max_abs_trend_z: float = 2.5
    spread_z_breakdown: float = 4.5
    min_tradable_fraction: float = 0.75
    min_cointegration_rank: int = 1
    max_adf_pvalue: float = 0.60
    min_beta_stability: float = 0.25
    max_half_life_multiple: float = 3.0


@dataclass(frozen=True)
class RegimeResult:
    frame: pd.DataFrame
    tradable_mask: pd.Series


class MarketRegimeDetector:
    """Regime filters for disabling spread trades when assumptions deteriorate."""

    def __init__(self, config: RegimeConfig | None = None) -> None:
        self.config = config or RegimeConfig()

    def detect(
        self,
        returns: pd.DataFrame,
        spread: pd.Series,
        cointegration_health: pd.DataFrame | None = None,
        rolling_adf_pvalue: pd.Series | None = None,
        rolling_half_life: pd.Series | None = None,
    ) -> RegimeResult:
        aligned_returns = returns.reindex(spread.index).dropna(how="all")
        spread = spread.reindex(aligned_returns.index).dropna()
        aligned_returns = aligned_returns.reindex(spread.index)

        realized_vol = aligned_returns.mean(axis=1).rolling(self.config.volatility_window).std()
        vol_cutoff = realized_vol.rolling(self.config.volatility_window * 8, min_periods=self.config.volatility_window).quantile(
            self.config.high_vol_quantile
        )
        high_vol = realized_vol > vol_cutoff

        trend = spread.rolling(self.config.trend_window).mean().diff(self.config.trend_window // 4)
        trend_z = trend / trend.rolling(self.config.trend_window).std().replace(0, np.nan)
        trend_break = trend_z.abs() > self.config.max_abs_trend_z

        spread_z = (spread - spread.rolling(self.config.volatility_window).mean()) / spread.rolling(self.config.volatility_window).std().replace(0, np.nan)
        spread_break = spread_z.abs() > self.config.spread_z_breakdown

        data_quality = aligned_returns.notna().mean(axis=1) >= self.config.min_tradable_fraction

        if cointegration_health is None or cointegration_health.empty:
            coint_rank = pd.Series(self.config.min_cointegration_rank, index=spread.index)
            beta_stability = pd.Series(1.0, index=spread.index)
        else:
            health = cointegration_health.reindex(spread.index).ffill()
            coint_rank = health["cointegration_rank"].fillna(0)
            beta_stability = health["beta_stability"].fillna(1.0)

        adf_pvalue = (
            rolling_adf_pvalue.reindex(spread.index).ffill()
            if rolling_adf_pvalue is not None
            else pd.Series(0.0, index=spread.index)
        )
        half_life = (
            rolling_half_life.reindex(spread.index).ffill()
            if rolling_half_life is not None
            else pd.Series(np.nan, index=spread.index)
        )
        median_half_life = half_life.rolling(self.config.volatility_window * 4, min_periods=self.config.volatility_window).median()
        slow_mean_reversion = half_life > (median_half_life * self.config.max_half_life_multiple)

        cointegration_unstable = (
            (coint_rank < self.config.min_cointegration_rank)
            | (adf_pvalue > self.config.max_adf_pvalue)
            | (beta_stability < self.config.min_beta_stability)
            | slow_mean_reversion.fillna(False)
        )
        tradable = (
            (~high_vol.fillna(False))
            & (~trend_break.fillna(False))
            & (~spread_break.fillna(False))
            & (~cointegration_unstable.fillna(False))
            & data_quality
        )
        status = self._status(high_vol, trend_break, spread_break, cointegration_unstable, data_quality, tradable)

        frame = pd.DataFrame(
            {
                "realized_vol": realized_vol,
                "vol_cutoff": vol_cutoff,
                "high_vol_regime": high_vol,
                "trend_z": trend_z,
                "trend_break": trend_break,
                "spread_z": spread_z,
                "spread_break": spread_break,
                "cointegration_rank": coint_rank,
                "rolling_adf_pvalue": adf_pvalue,
                "beta_stability": beta_stability,
                "rolling_half_life": half_life,
                "cointegration_unstable": cointegration_unstable,
                "slow_mean_reversion": slow_mean_reversion,
                "data_quality_ok": data_quality,
                "tradable": tradable,
                "status": status,
            }
        )
        return RegimeResult(frame=frame, tradable_mask=tradable.rename("tradable"))

    @staticmethod
    def _status(
        high_vol: pd.Series,
        trend_break: pd.Series,
        spread_break: pd.Series,
        cointegration_unstable: pd.Series,
        data_quality: pd.Series,
        tradable: pd.Series,
    ) -> pd.Series:
        statuses = []
        for timestamp in tradable.index:
            if not bool(data_quality.loc[timestamp]):
                statuses.append("DATA QUALITY DEGRADED")
            elif bool(spread_break.fillna(False).loc[timestamp]):
                statuses.append("SPREAD BREAKDOWN")
            elif bool(cointegration_unstable.fillna(False).loc[timestamp]):
                statuses.append("COINTEGRATION UNSTABLE")
            elif bool(high_vol.fillna(False).loc[timestamp]):
                statuses.append("HIGH VOLATILITY REGIME")
            elif bool(trend_break.fillna(False).loc[timestamp]):
                statuses.append("TREND DISLOCATION")
            elif bool(tradable.loc[timestamp]):
                statuses.append("TRADING ENABLED")
            else:
                statuses.append("TRADING DISABLED")
        return pd.Series(statuses, index=tradable.index, name="status")
