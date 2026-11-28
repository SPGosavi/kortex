"""Cross-language BullMQ hello-world (Plan §6, step 9).

A Node producer (``apps/bff/src/queues/hello.ts``) adds a job to ``kortex-hello``.
This Python worker processes it, streaming fake per-model progress to the run's
Redis Stream, which the Node side reads back.

Run:  uv run python -m workers.hello_worker
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from workers.progress import ProgressPublisher, RedisStreamPublisher, redis_cancel_checker

QUEUE_NAME = "kortex-hello"


class HelloJob(BaseModel):
    """Job payload. Must match ``HelloJob`` in ``apps/bff/src/queues/hello.ts``."""

    run_id: str = Field(min_length=1)
    models: int = Field(default=5, ge=1, le=20)
    model_delay_sec: float = Field(default=1.0, ge=0, le=60)


def simulate_run(
    payload: HelloJob,
    publisher: ProgressPublisher,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Blocking fake training run. ``time.sleep`` stands in for ``model.fit()``."""
    run_id = payload.run_id
    publisher.publish(run_id, {"type": "run.started", "run_id": run_id})
    for i in range(payload.models):
        time.sleep(payload.model_delay_sec)
        publisher.publish(
            run_id,
            {
                "type": "run.model_complete",
                "run_id": run_id,
                "name": f"model_{i + 1}",
                "status": "done",
                "primary_score": round(0.5 + 0.4 * (i + 1) / payload.models, 3),
            },
        )
        if should_cancel is not None and should_cancel():
            summary = {"type": "run.cancelled", "run_id": run_id}
            publisher.publish(run_id, summary)
            return summary
    summary = {"type": "run.completed", "run_id": run_id, "models": payload.models}
    publisher.publish(run_id, summary)
    return summary


def make_processor(
    publisher: ProgressPublisher,
    cancel_checker_for: Callable[[str], Callable[[], bool]] | None = None,
) -> Callable[[Any, str], Any]:
    async def process(job: Any, _job_token: str) -> dict[str, Any]:
        payload = HelloJob.model_validate(job.data)
        should_cancel = cancel_checker_for(payload.run_id) if cancel_checker_for else None
        # Off the event loop, so BullMQ's lock renewal keeps running (ADR-004).
        return await asyncio.to_thread(simulate_run, payload, publisher, should_cancel)

    return process


async def main() -> None:
    import redis
    from bullmq import Worker

    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379")
    sync_redis = redis.Redis.from_url(redis_url)
    processor = make_processor(
        RedisStreamPublisher(sync_redis),
        lambda run_id: redis_cancel_checker(sync_redis, run_id),
    )
    worker = Worker(QUEUE_NAME, processor, {"connection": redis_url, "lockDuration": 30000})

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows: fall back to KeyboardInterrupt
            pass

    print(f"[hello_worker] listening on '{QUEUE_NAME}' at {redis_url}", flush=True)
    try:
        await stop.wait()
    finally:
        await worker.close()
        sync_redis.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
