from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd


BINANCE_INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "6h": 21_600_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
}


def to_utc_timestamp(value: Any) -> pd.Timestamp:
    """Normalize datetimes into timezone-aware UTC pandas timestamps."""
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize(timezone.utc)
    return ts.tz_convert(timezone.utc)


def to_milliseconds(value: Any) -> int:
    return int(to_utc_timestamp(value).timestamp() * 1000)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)

