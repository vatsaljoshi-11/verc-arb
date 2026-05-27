from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import pandas as pd


@dataclass(frozen=True)
class WalkForwardConfig:
    train_window: int = 720
    test_window: int = 240
    step: int = 240


@dataclass(frozen=True)
class ValidationReport:
    walk_forward: pd.DataFrame
    sensitivity: pd.DataFrame


class WalkForwardValidator:
    """Utility class for walk-forward and parameter sensitivity validation.

    The validator intentionally delegates model fitting to a callable so it can
    be used by research notebooks, CLI jobs, or future distributed workers.
    """

    def __init__(self, config: WalkForwardConfig | None = None) -> None:
        self.config = config or WalkForwardConfig()

    def splits(self, index: pd.Index) -> list[tuple[pd.Index, pd.Index]]:
        splits = []
        train = self.config.train_window
        test = self.config.test_window
        step = self.config.step
        for start in range(0, max(len(index) - train - test + 1, 0), step):
            train_idx = index[start : start + train]
            test_idx = index[start + train : start + train + test]
            if len(train_idx) == train and len(test_idx) == test:
                splits.append((train_idx, test_idx))
        return splits

    def run(
        self,
        prices: pd.DataFrame,
        runner: Callable[[pd.DataFrame], dict[str, float]],
    ) -> pd.DataFrame:
        rows = []
        for fold, (train_idx, test_idx) in enumerate(self.splits(prices.index), start=1):
            train_metrics = runner(prices.loc[train_idx])
            test_metrics = runner(prices.loc[test_idx])
            rows.append(
                {
                    "fold": fold,
                    "train_start": train_idx[0],
                    "train_end": train_idx[-1],
                    "test_start": test_idx[0],
                    "test_end": test_idx[-1],
                    "train_sharpe": train_metrics.get("sharpe"),
                    "test_sharpe": test_metrics.get("sharpe"),
                    "train_return": train_metrics.get("total_return"),
                    "test_return": test_metrics.get("total_return"),
                    "test_max_drawdown": test_metrics.get("max_drawdown"),
                    "test_turnover": test_metrics.get("turnover"),
                }
            )
        return pd.DataFrame(rows)


def parameter_sensitivity(
    values: Iterable[tuple[int, float]],
    runner: Callable[[int, float], dict[str, float]],
) -> pd.DataFrame:
    rows = []
    for z_window, entry_z in values:
        metrics = runner(z_window, entry_z)
        rows.append({"z_window": z_window, "entry_z": entry_z, **metrics})
    return pd.DataFrame(rows)

