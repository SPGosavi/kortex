"""Run progress publishing over Redis Streams (ADR-004).

Each run has one Stream, ``kortex:run:{run_id}:events``. Every entry has a single
``data`` field holding the JSON event. The Stream entry ID doubles as the SSE
``Last-Event-ID``, so the BFF resumes a dropped connection with one ``XREAD``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any, Protocol

STREAM_MAXLEN = 1000
STREAM_TTL_SECONDS = 86400


def to_jsonable(value: Any) -> Any:
    """Replace NaN/±inf with None (recursively) and numpy scalars with Python ones.

    Node's ``JSON.parse`` rejects ``NaN``/``Infinity``, and BullMQ serializes with
    ``allow_nan=False``, so everything crossing the queue goes through this.
    """
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (TypeError, ValueError):
            return value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def stream_key(run_id: str) -> str:
    return f"kortex:run:{run_id}:events"


def cancel_key(run_id: str) -> str:
    return f"kortex:run:{run_id}:cancel"


class ProgressPublisher(Protocol):
    def publish(self, run_id: str, event: dict[str, Any]) -> str:
        """Append an event to the run's stream and return its entry ID."""
        ...


class RedisStreamPublisher:
    """Publishes events with a synchronous redis-py client.

    Synchronous on purpose: it's called from the training thread (via
    ``on_model_complete``), never from the worker's event loop.
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        maxlen: int = STREAM_MAXLEN,
        ttl_seconds: int = STREAM_TTL_SECONDS,
    ) -> None:
        self._redis = redis_client
        self._maxlen = maxlen
        self._ttl = ttl_seconds

    def publish(self, run_id: str, event: dict[str, Any]) -> str:
        key = stream_key(run_id)
        entry_id = self._redis.xadd(
            key,
            {"data": json.dumps(to_jsonable(event), allow_nan=False)},
            maxlen=self._maxlen,
            approximate=True,
        )
        self._redis.expire(key, self._ttl)
        return entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)


class InMemoryPublisher:
    """Test double that records events per run."""

    def __init__(self) -> None:
        self.events: dict[str, list[dict[str, Any]]] = {}

    def publish(self, run_id: str, event: dict[str, Any]) -> str:
        stream = self.events.setdefault(run_id, [])
        stream.append(to_jsonable(event))
        return f"0-{len(stream)}"


def redis_cancel_checker(redis_client: Any, run_id: str) -> Callable[[], bool]:
    """Return a callable that reports whether the BFF has requested cancellation."""
    key = cancel_key(run_id)
    return lambda: bool(redis_client.exists(key))
