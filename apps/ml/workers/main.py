"""BullMQ worker process for the ``kortex-profile`` and ``kortex-train`` queues.

Run:  uv run python -m workers.main

Python workers never touch Postgres: they read inputs from object storage,
stream progress to Redis, and return a contract result as the BullMQ job's
return value. The BFF is the single writer to the database (ADR-004).
"""

from __future__ import annotations

import asyncio
import os
import signal
from typing import Any

from pydantic import ValidationError

from core.storage import ObjectStore, store_from_env
from workers.contracts import PROFILE_QUEUE, TRAIN_QUEUE, ProfileJob, TrainJob
from workers.jobs import UnreadableFileError, handle_profile, handle_train
from workers.progress import ProgressPublisher, redis_cancel_checker, to_jsonable

# Long enough that a slow Redis round-trip never loses the lock; renewal keeps
# working during training because handlers run off the event loop.
LOCK_DURATION_MS = 60_000


def _unrecoverable(exc: Exception) -> Exception:
    from bullmq import UnrecoverableError

    return UnrecoverableError(str(exc))


def make_profile_processor(store: ObjectStore):
    async def process(job: Any, _token: str) -> dict[str, Any]:
        try:
            payload = ProfileJob.model_validate(job.data)
        except ValidationError as exc:
            raise _unrecoverable(exc) from exc
        try:
            result = await asyncio.to_thread(handle_profile, payload, store)
        except (FileNotFoundError, UnreadableFileError) as exc:
            raise _unrecoverable(exc) from exc
        return to_jsonable(result.model_dump(mode="json"))

    return process


def make_train_processor(store: ObjectStore, publisher: ProgressPublisher, sync_redis: Any):
    async def process(job: Any, _token: str) -> dict[str, Any]:
        try:
            payload = TrainJob.model_validate(job.data)
        except ValidationError as exc:
            raise _unrecoverable(exc) from exc
        should_cancel = redis_cancel_checker(sync_redis, payload.run_id) if sync_redis else None
        try:
            result = await asyncio.to_thread(
                handle_train, payload, store, publisher, should_cancel
            )
        except (FileNotFoundError, ValueError) as exc:
            # Missing file / bad target column: retrying won't help.
            raise _unrecoverable(exc) from exc
        return to_jsonable(result.model_dump(mode="json"))

    return process


async def start_workers() -> tuple[list[Any], Any]:
    import redis
    from bullmq import Worker

    from workers.progress import RedisStreamPublisher

    redis_url = os.environ.get("REDIS_URL", "redis://localhost:6379")
    concurrency = int(os.environ.get("TRAIN_CONCURRENCY", "1"))
    drain_delay = float(os.environ.get("BULLMQ_DRAIN_DELAY", "5"))
    stalled_interval = int(os.environ.get("BULLMQ_STALLED_INTERVAL", "30000"))

    store = store_from_env()
    sync_redis = redis.Redis.from_url(redis_url)
    publisher = RedisStreamPublisher(sync_redis)

    opts: dict[str, Any] = {
        "connection": redis_url,
        "lockDuration": LOCK_DURATION_MS,
        "drainDelay": drain_delay,
        "stalledInterval": stalled_interval,
    }
    workers = [
        Worker(PROFILE_QUEUE, make_profile_processor(store), {**opts, "concurrency": 2}),
        Worker(
            TRAIN_QUEUE,
            make_train_processor(store, publisher, sync_redis),
            {**opts, "concurrency": concurrency},
        ),
    ]
    print(
        f"[workers] listening on '{PROFILE_QUEUE}', '{TRAIN_QUEUE}' at {redis_url}",
        flush=True,
    )
    return workers, sync_redis


async def close_workers(workers: list[Any], sync_redis: Any) -> None:
    await asyncio.gather(*(w.close() for w in workers))
    sync_redis.close()


async def main() -> None:
    workers, sync_redis = await start_workers()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows: fall back to KeyboardInterrupt
            pass

    try:
        await stop.wait()
    finally:
        await close_workers(workers, sync_redis)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
