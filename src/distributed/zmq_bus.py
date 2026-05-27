from __future__ import annotations

import json
from typing import Any

import zmq
import zmq.asyncio


class ZMQEventPublisher:
    """ZeroMQ publisher for low-latency fanout of research/execution events."""

    def __init__(self, endpoint: str = "tcp://127.0.0.1:5557") -> None:
        self.context = zmq.asyncio.Context.instance()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.bind(endpoint)

    async def publish(self, topic: str, event: dict[str, Any]) -> None:
        await self.socket.send_multipart([topic.encode("utf-8"), json.dumps(event, default=str).encode("utf-8")])

    def close(self) -> None:
        self.socket.close(linger=0)


class ZMQEventSubscriber:
    def __init__(self, endpoint: str = "tcp://127.0.0.1:5557", topic: str = "") -> None:
        self.context = zmq.asyncio.Context.instance()
        self.socket = self.context.socket(zmq.SUB)
        self.socket.connect(endpoint)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, topic)

    async def recv(self) -> tuple[str, dict[str, Any]]:
        topic, payload = await self.socket.recv_multipart()
        return topic.decode("utf-8"), json.loads(payload.decode("utf-8"))

    def close(self) -> None:
        self.socket.close(linger=0)

