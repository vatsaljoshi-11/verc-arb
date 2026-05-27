from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, AsyncIterator

import redis.asyncio as redis


def _json_default(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable")


class RedisPubSubBus:
    """Async Redis Pub/Sub transport used to decouple distributed components."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        self.client = redis.from_url(redis_url, decode_responses=True)

    async def publish(self, channel: str, event: dict[str, Any]) -> int:
        payload = json.dumps(event, default=_json_default)
        return int(await self.client.publish(channel, payload))

    async def subscribe(self, channel: str) -> AsyncIterator[dict[str, Any]]:
        pubsub = self.client.pubsub()
        await pubsub.subscribe(channel)
        try:
            async for message in pubsub.listen():
                if message["type"] != "message":
                    continue
                yield json.loads(message["data"])
        finally:
            await pubsub.unsubscribe(channel)
            await pubsub.close()

    async def close(self) -> None:
        await self.client.aclose()

