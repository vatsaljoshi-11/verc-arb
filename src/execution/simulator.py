from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionConfig:
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    taker_probability: float = 0.65
    base_spread_bps: float = 2.0
    base_slippage_bps: float = 1.0
    volatility_slippage_multiplier: float = 275.0
    spread_widening_multiplier: float = 250.0
    latency_ms: int = 250
    latency_vol_multiplier: float = 60.0
    impact_coefficient: float = 0.16
    max_participation_rate: float = 0.015
    min_fill_ratio: float = 0.30
    queue_fill_decay: float = 8.0
    bar_volume_fraction_of_daily: float = 1.0 / 24.0
    daily_volume_usd: Mapping[str, float] | None = None


@dataclass(frozen=True)
class ExecutionReport:
    timestamp: pd.Timestamp
    desired_turnover_usd: float
    turnover_usd: float
    unfilled_notional_usd: float
    maker_fee_usd: float
    taker_fee_usd: float
    spread_cost_usd: float
    slippage_usd: float
    impact_usd: float
    latency_cost_usd: float
    total_cost_usd: float
    fill_ratio: float
    participation_rate: float
    fill_weights: pd.Series


class ExecutionSimulator:
    """Execution-cost simulator with liquidity, queueing, and impact frictions.

    The model is deliberately conservative. It mixes maker/taker fees, half-spread
    crossing, volatility-adjusted slippage, latency drift, capacity-constrained
    partial fills, and the empirical square-root market-impact law.
    """

    def __init__(self, config: ExecutionConfig | None = None) -> None:
        self.config = config or ExecutionConfig()

    def rebalance(
        self,
        timestamp: pd.Timestamp,
        current_weights: pd.Series,
        target_weights: pd.Series,
        equity: float,
        market_volatility: pd.Series | None = None,
        bar_volume_usd: pd.Series | None = None,
    ) -> ExecutionReport:
        assets = sorted(set(current_weights.index) | set(target_weights.index))
        current = current_weights.reindex(assets).fillna(0.0)
        target = target_weights.reindex(assets).fillna(0.0)
        delta = target - current
        desired_notional = (delta.abs() * equity).rename("desired_notional")
        signed_desired_notional = (delta * equity).rename("signed_desired_notional")
        desired_turnover = float(desired_notional.sum())

        vol = self._aligned_volatility(assets, market_volatility)
        capacity = self._bar_capacity(assets, bar_volume_usd)
        fill_ratio_by_asset = self._fill_ratio(desired_notional, capacity, vol)
        filled_notional = desired_notional * fill_ratio_by_asset
        signed_filled_notional = signed_desired_notional * fill_ratio_by_asset

        turnover = float(filled_notional.sum())
        unfilled = max(desired_turnover - turnover, 0.0)
        fill_ratio = turnover / desired_turnover if desired_turnover > 1e-12 else 1.0
        participation = float((filled_notional / capacity.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0).max())

        maker_notional = turnover * (1.0 - self.config.taker_probability)
        taker_notional = turnover * self.config.taker_probability
        maker_fee = maker_notional * self.config.maker_fee_bps / 10_000.0
        taker_fee = taker_notional * self.config.taker_fee_bps / 10_000.0
        spread_cost = self._spread_cost(filled_notional, vol)
        slippage = self._slippage_cost(filled_notional, vol)
        impact = self._square_root_impact(filled_notional, capacity, vol)
        latency = self._latency_cost(filled_notional, vol)
        total = maker_fee + taker_fee + spread_cost + slippage + impact + latency

        filled_delta_weights = signed_filled_notional / max(equity, 1e-12)
        fill_weights = (current + filled_delta_weights).rename("weight")

        return ExecutionReport(
            timestamp=timestamp,
            desired_turnover_usd=desired_turnover,
            turnover_usd=turnover,
            unfilled_notional_usd=unfilled,
            maker_fee_usd=maker_fee,
            taker_fee_usd=taker_fee,
            spread_cost_usd=spread_cost,
            slippage_usd=slippage,
            impact_usd=impact,
            latency_cost_usd=latency,
            total_cost_usd=total,
            fill_ratio=fill_ratio,
            participation_rate=participation,
            fill_weights=fill_weights,
        )

    def _aligned_volatility(self, assets: list[str], market_volatility: pd.Series | None) -> pd.Series:
        if market_volatility is None:
            return pd.Series(0.01, index=assets)
        median = float(market_volatility.median()) if len(market_volatility.dropna()) else 0.01
        if not np.isfinite(median):
            median = 0.01
        return market_volatility.reindex(assets).fillna(median).clip(lower=1e-6)

    def _bar_capacity(self, assets: list[str], bar_volume_usd: pd.Series | None) -> pd.Series:
        if bar_volume_usd is not None:
            volume = bar_volume_usd.reindex(assets).fillna(float(bar_volume_usd.median()))
        elif self.config.daily_volume_usd is not None:
            volume = pd.Series(self.config.daily_volume_usd).reindex(assets).fillna(500_000_000.0)
            volume = volume * self.config.bar_volume_fraction_of_daily
        else:
            volume = pd.Series(500_000_000.0 * self.config.bar_volume_fraction_of_daily, index=assets)
        return (volume * self.config.max_participation_rate).clip(lower=1.0)

    def _fill_ratio(self, desired_notional: pd.Series, capacity: pd.Series, vol: pd.Series) -> pd.Series:
        raw_capacity_ratio = (capacity / desired_notional.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        queue_decay = np.exp(-self.config.queue_fill_decay * vol.reindex(desired_notional.index).fillna(vol.median()))
        queue_adjusted = raw_capacity_ratio.clip(upper=1.0) * queue_decay.clip(lower=0.35, upper=1.0)
        ratio = queue_adjusted.clip(lower=self.config.min_fill_ratio, upper=1.0)
        return ratio.where(desired_notional > 1e-12, 1.0)

    def _spread_cost(self, filled_notional: pd.Series, vol: pd.Series) -> float:
        spread_bps = self.config.base_spread_bps + self.config.spread_widening_multiplier * vol
        half_spread_cost = filled_notional * spread_bps / 2.0 / 10_000.0
        return float(half_spread_cost.sum())

    def _slippage_cost(self, filled_notional: pd.Series, vol: pd.Series) -> float:
        slippage_bps = self.config.base_slippage_bps + self.config.volatility_slippage_multiplier * vol
        return float((filled_notional * slippage_bps / 10_000.0).sum())

    def _latency_cost(self, filled_notional: pd.Series, vol: pd.Series) -> float:
        latency_seconds = self.config.latency_ms / 1000.0
        latency_bps = self.config.latency_vol_multiplier * vol * np.sqrt(max(latency_seconds, 1e-9))
        return float((filled_notional * latency_bps / 10_000.0).sum())

    def _square_root_impact(self, filled_notional: pd.Series, capacity: pd.Series, vol: pd.Series) -> float:
        participation = (filled_notional / capacity.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        vol_bps = vol * 10_000.0
        impact_bps = self.config.impact_coefficient * vol_bps * np.sqrt(participation.clip(lower=0.0))
        return float((filled_notional * impact_bps / 10_000.0).sum())
