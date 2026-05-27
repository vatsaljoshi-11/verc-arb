from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalConfig:
    zscore_window: int = 96
    entry_z: float = 2.0
    exit_z: float = 0.35
    cooldown_bars: int = 8
    debounce_bars: int = 2
    min_holding_bars: int = 6
    max_holding_bars: int = 96
    volatility_adjusted: bool = True
    threshold_floor: float = 1.50
    threshold_cap: float = 3.75


@dataclass(frozen=True)
class SignalResult:
    frame: pd.DataFrame
    trades: pd.DataFrame


class RollingZScoreSignalGenerator:
    """Mean-reversion signal engine with debouncing and overtrading controls.

    A single threshold touch is often microstructure noise. The engine requires
    a signal to persist for `debounce_bars`, enforces a minimum hold before
    ordinary exits, and applies a cooldown after liquidation. Forced exits still
    occur immediately when a regime filter says the spread is not tradable.
    """

    def __init__(self, config: SignalConfig | None = None) -> None:
        self.config = config or SignalConfig()

    def generate(self, spread: pd.Series, tradable_mask: pd.Series | None = None) -> SignalResult:
        spread = spread.dropna().astype(float)
        mean = spread.rolling(self.config.zscore_window).mean()
        vol = spread.rolling(self.config.zscore_window).std()
        zscore = ((spread - mean) / vol.replace(0, np.nan)).rename("zscore")
        entry_threshold = self._entry_threshold(vol)
        mask = tradable_mask.reindex(spread.index).fillna(False).astype(bool) if tradable_mask is not None else pd.Series(True, index=spread.index)

        position = 0
        bars_in_position = 0
        cooldown = 0
        pending_direction = 0
        pending_count = 0
        positions: list[int] = []
        actions: list[str] = []
        cooldown_remaining: list[int] = []
        holding_periods: list[int] = []
        debounce_counts: list[int] = []

        for timestamp in spread.index:
            z = zscore.loc[timestamp]
            threshold = entry_threshold.loc[timestamp]
            action = "hold"

            if cooldown > 0:
                cooldown -= 1

            if not mask.loc[timestamp] or not np.isfinite(z):
                if position != 0:
                    action = "force_exit"
                position = 0
                bars_in_position = 0
                pending_direction = 0
                pending_count = 0
            elif position == 0 and cooldown == 0 and np.isfinite(threshold):
                desired_direction = 0
                if z > threshold:
                    desired_direction = -1
                elif z < -threshold:
                    desired_direction = 1

                if desired_direction == 0:
                    pending_direction = 0
                    pending_count = 0
                elif desired_direction == pending_direction:
                    pending_count += 1
                else:
                    pending_direction = desired_direction
                    pending_count = 1

                if pending_direction != 0 and pending_count >= self.config.debounce_bars:
                    position = pending_direction
                    bars_in_position = 1
                    action = "enter_short_spread" if position < 0 else "enter_long_spread"
                    pending_direction = 0
                    pending_count = 0
            else:
                bars_in_position = bars_in_position + 1 if position != 0 else 0
                exit_due_to_mean_reversion = abs(z) < self.config.exit_z
                exit_due_to_age = position != 0 and bars_in_position >= self.config.max_holding_bars
                min_hold_satisfied = bars_in_position >= self.config.min_holding_bars
                if position != 0 and ((exit_due_to_mean_reversion and min_hold_satisfied) or exit_due_to_age):
                    action = "exit_spread"
                    position = 0
                    bars_in_position = 0
                    cooldown = self.config.cooldown_bars

            positions.append(position)
            actions.append(action)
            cooldown_remaining.append(cooldown)
            holding_periods.append(bars_in_position)
            debounce_counts.append(pending_count)

        frame = pd.DataFrame(
            {
                "spread": spread,
                "zscore": zscore,
                "entry_threshold": entry_threshold,
                "position": positions,
                "action": actions,
                "tradable": mask,
                "cooldown_remaining": cooldown_remaining,
                "holding_period": holding_periods,
                "debounce_count": debounce_counts,
            }
        )
        trades = frame.loc[frame["action"] != "hold"].copy()
        return SignalResult(frame=frame, trades=trades)

    def _entry_threshold(self, rolling_vol: pd.Series) -> pd.Series:
        base = pd.Series(self.config.entry_z, index=rolling_vol.index)
        if not self.config.volatility_adjusted:
            return base
        median_vol = rolling_vol.rolling(self.config.zscore_window * 4, min_periods=self.config.zscore_window).median()
        vol_multiplier = (rolling_vol / median_vol.replace(0, np.nan)).clip(lower=0.75, upper=1.75)
        return (base * vol_multiplier).clip(self.config.threshold_floor, self.config.threshold_cap).fillna(base)
