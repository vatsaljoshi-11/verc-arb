from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Iterable

import aiohttp
import pandas as pd
import websockets

from src.utils.logging import get_logger
from src.utils.time import BINANCE_INTERVAL_MS, to_milliseconds, utc_now


BINANCE_KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_asset_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "ignore",
]


@dataclass(frozen=True)
class BinanceDownloaderConfig:
    base_url: str = "https://api.binance.com"
    interval: str = "1h"
    request_limit: int = 1000
    max_retries: int = 5
    retry_backoff_seconds: float = 1.5
    request_timeout_seconds: int = 30


class BinanceHistoricalDownloader:
    """Async OHLCV downloader for Binance public klines.

    The class intentionally returns clean pandas frames instead of exchange-native
    arrays. Research systems should isolate venue quirks at ingestion boundaries.
    """

    def __init__(self, config: BinanceDownloaderConfig | None = None) -> None:
        self.config = config or BinanceDownloaderConfig()
        if self.config.interval not in BINANCE_INTERVAL_MS:
            raise ValueError(f"Unsupported Binance interval: {self.config.interval}")
        self.logger = get_logger(self.__class__.__name__)

    async def fetch_symbol(
        self,
        symbol: str,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        start_ms = to_milliseconds(start)
        end_ms = to_milliseconds(end) if end is not None else to_milliseconds(utc_now())
        interval_ms = BINANCE_INTERVAL_MS[self.config.interval]
        rows: list[list[Any]] = []

        timeout = aiohttp.ClientTimeout(total=self.config.request_timeout_seconds)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            cursor = start_ms
            while cursor < end_ms:
                payload = await self._request_klines(session, symbol, cursor, end_ms)
                if not payload:
                    break
                rows.extend(payload)
                last_open = int(payload[-1][0])
                next_cursor = last_open + interval_ms
                if next_cursor <= cursor:
                    break
                cursor = next_cursor
                await asyncio.sleep(0.05)

        frame = self._klines_to_frame(rows, symbol)
        return frame.loc[(frame.index >= pd.to_datetime(start, utc=True)) & (frame.index <= pd.to_datetime(end_ms, unit="ms", utc=True))]

    async def fetch_many(
        self,
        symbols: Iterable[str],
        start: str | pd.Timestamp,
        end: str | pd.Timestamp | None = None,
    ) -> dict[str, pd.DataFrame]:
        tasks = [self.fetch_symbol(symbol, start, end) for symbol in symbols]
        results = await asyncio.gather(*tasks)
        return dict(zip(symbols, results, strict=True))

    async def _request_klines(
        self,
        session: aiohttp.ClientSession,
        symbol: str,
        start_ms: int,
        end_ms: int,
    ) -> list[list[Any]]:
        url = f"{self.config.base_url}/api/v3/klines"
        params = {
            "symbol": symbol.upper(),
            "interval": self.config.interval,
            "startTime": start_ms,
            "endTime": end_ms,
            "limit": self.config.request_limit,
        }

        for attempt in range(1, self.config.max_retries + 1):
            try:
                async with session.get(url, params=params) as response:
                    if response.status in {418, 429}:
                        retry_after = float(response.headers.get("Retry-After", self.config.retry_backoff_seconds))
                        self.logger.warning("Rate limited by Binance; sleeping %.2fs", retry_after)
                        await asyncio.sleep(retry_after)
                        continue
                    response.raise_for_status()
                    return await response.json()
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                wait = self.config.retry_backoff_seconds * attempt
                self.logger.warning("Kline request failed for %s attempt %d/%d: %s", symbol, attempt, self.config.max_retries, exc)
                await asyncio.sleep(wait)
        raise RuntimeError(f"Failed to download klines for {symbol} after {self.config.max_retries} attempts")

    @staticmethod
    def _klines_to_frame(rows: list[list[Any]], symbol: str) -> pd.DataFrame:
        if not rows:
            return pd.DataFrame(columns=["symbol", "open", "high", "low", "close", "volume"])

        frame = pd.DataFrame(rows, columns=BINANCE_KLINE_COLUMNS)
        numeric_cols = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_asset_volume",
            "trade_count",
            "taker_buy_base_volume",
            "taker_buy_quote_volume",
        ]
        frame[numeric_cols] = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
        frame["timestamp"] = pd.to_datetime(frame["open_time"], unit="ms", utc=True)
        frame["symbol"] = symbol.upper()
        frame = frame.set_index("timestamp").sort_index()
        return frame[
            [
                "symbol",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_asset_volume",
                "trade_count",
            ]
        ]


@dataclass(frozen=True)
class BinanceStreamConfig:
    websocket_url: str = "wss://stream.binance.com:9443/stream"
    interval: str = "1m"
    reconnect_backoff_seconds: float = 2.0


class BinanceWebSocketStreamer:
    """Kline websocket streamer yielding normalized market events."""

    def __init__(self, symbols: Iterable[str], config: BinanceStreamConfig | None = None) -> None:
        self.symbols = [symbol.upper() for symbol in symbols]
        self.config = config or BinanceStreamConfig()
        self.logger = get_logger(self.__class__.__name__)

    @property
    def stream_url(self) -> str:
        streams = "/".join(f"{symbol.lower()}@kline_{self.config.interval}" for symbol in self.symbols)
        return f"{self.config.websocket_url}?streams={streams}"

    async def events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            try:
                async with websockets.connect(self.stream_url, ping_interval=20, ping_timeout=20) as websocket:
                    self.logger.info("Connected Binance websocket: %s", self.stream_url)
                    async for message in websocket:
                        event = self._parse_message(message)
                        if event is not None:
                            yield event
            except Exception as exc:  # websocket libraries raise several transport-specific subclasses.
                self.logger.warning("Websocket disconnected: %s", exc)
                await asyncio.sleep(self.config.reconnect_backoff_seconds)

    @staticmethod
    def _parse_message(message: str | bytes) -> dict[str, Any] | None:
        payload = json.loads(message)
        data = payload.get("data", payload)
        if data.get("e") != "kline":
            return None
        kline = data["k"]
        return {
            "event_time": pd.to_datetime(data["E"], unit="ms", utc=True),
            "timestamp": pd.to_datetime(kline["t"], unit="ms", utc=True),
            "symbol": kline["s"],
            "interval": kline["i"],
            "open": float(kline["o"]),
            "high": float(kline["h"]),
            "low": float(kline["l"]),
            "close": float(kline["c"]),
            "volume": float(kline["v"]),
            "is_closed": bool(kline["x"]),
        }

