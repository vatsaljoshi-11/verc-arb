from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.ingestion.binance import (
    BinanceDownloaderConfig,
    BinanceHistoricalDownloader,
    BinanceStreamConfig,
    BinanceWebSocketStreamer,
)
from src.utils.logging import get_logger


class HistoricalDataCollector:
    """Coordinates historical downloads and persistence."""

    def __init__(self, output_dir: str | Path, downloader: BinanceHistoricalDownloader | None = None) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.downloader = downloader or BinanceHistoricalDownloader()
        self.logger = get_logger(self.__class__.__name__)

    @classmethod
    def from_config(cls, output_dir: str | Path, config: dict) -> "HistoricalDataCollector":
        downloader = BinanceHistoricalDownloader(BinanceDownloaderConfig(**config))
        return cls(output_dir=output_dir, downloader=downloader)

    async def collect(
        self,
        symbols: Iterable[str],
        start: str | pd.Timestamp,
        end: str | pd.Timestamp | None = None,
    ) -> dict[str, Path]:
        frames = await self.downloader.fetch_many(symbols, start=start, end=end)
        paths: dict[str, Path] = {}
        for symbol, frame in frames.items():
            path = self.output_dir / f"{symbol}_{self.downloader.config.interval}.parquet"
            frame.to_parquet(path)
            paths[symbol] = path
            self.logger.info("Wrote %s rows for %s to %s", len(frame), symbol, path)
        return paths


class LiveMarketDataCollector:
    """Consumes Binance websockets and pushes closed candles into an asyncio queue."""

    def __init__(self, symbols: Iterable[str], interval: str = "1m") -> None:
        self.streamer = BinanceWebSocketStreamer(symbols, BinanceStreamConfig(interval=interval))
        self.queue: asyncio.Queue[dict] = asyncio.Queue()
        self.logger = get_logger(self.__class__.__name__)

    async def run(self, closed_only: bool = True) -> None:
        async for event in self.streamer.events():
            if closed_only and not event["is_closed"]:
                continue
            await self.queue.put(event)
            self.logger.debug("Queued market event: %s %s", event["symbol"], event["timestamp"])

