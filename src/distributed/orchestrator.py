from __future__ import annotations

import asyncio
from dataclasses import dataclass

from src.distributed.redis_bus import RedisPubSubBus
from src.distributed.zmq_bus import ZMQEventPublisher
from src.ingestion.collectors import LiveMarketDataCollector
from src.utils.logging import get_logger


@dataclass(frozen=True)
class PipelineChannels:
    market: str = "vecm_arb.market"
    signals: str = "vecm_arb.signals"
    portfolio: str = "vecm_arb.portfolio"
    execution: str = "vecm_arb.execution"


class DistributedMarketFeed:
    """Bridges Binance websocket candles into Redis and ZeroMQ channels."""

    def __init__(
        self,
        collector: LiveMarketDataCollector,
        redis_bus: RedisPubSubBus,
        zmq_publisher: ZMQEventPublisher | None = None,
        channels: PipelineChannels | None = None,
    ) -> None:
        self.collector = collector
        self.redis_bus = redis_bus
        self.zmq_publisher = zmq_publisher
        self.channels = channels or PipelineChannels()
        self.logger = get_logger(self.__class__.__name__)

    async def run(self) -> None:
        producer = asyncio.create_task(self.collector.run(closed_only=True))
        try:
            while True:
                event = await self.collector.queue.get()
                await self.redis_bus.publish(self.channels.market, event)
                if self.zmq_publisher is not None:
                    await self.zmq_publisher.publish(self.channels.market, event)
                self.logger.info("Published market event: %s %s", event["symbol"], event["timestamp"])
        finally:
            producer.cancel()

