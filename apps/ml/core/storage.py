"""Object storage for uploaded datasets and model artifacts.

Jobs carry only a storage key (claim-check, ADR-004); workers load the bytes
through an ``ObjectStore``. ``STORAGE_DRIVER`` picks the backend:

- ``local`` (default): files under ``LOCAL_STORAGE_DIR`` (default ``<repo>/.data/storage``).
  Docker-free development.
- ``s3``: MinIO / S3. Not implemented yet (Phase 2).

Key layout, shared with the BFF: ``datasets/{dataset_id}/{filename}``,
``models/{run_id}/{algorithm}.pkl``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOCAL_DIR = _REPO_ROOT / ".data" / "storage"

_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")


class ObjectStore(Protocol):
    def put_bytes(self, key: str, data: bytes) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...


def validate_key(key: str) -> str:
    """Accept only ``a/b/c.ext``-style keys: no traversal, no absolute paths."""
    parts = key.split("/")
    if not key or any(p in ("", ".", "..") or not _SEGMENT.match(p) for p in parts):
        raise ValueError(f"Invalid storage key: {key!r}")
    return key


def dataset_key(dataset_id: str, filename: str) -> str:
    return validate_key(f"datasets/{dataset_id}/{filename}")


class LocalFileStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    def _path(self, key: str) -> Path:
        return self.root.joinpath(*validate_key(key).split("/"))

    def put_bytes(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)  # atomic, so readers never see a half-written file

    def get_bytes(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()


def store_from_env(env: Mapping[str, str] = os.environ) -> ObjectStore:
    driver = env.get("STORAGE_DRIVER", "local").lower()
    if driver == "local":
        return LocalFileStore(env.get("LOCAL_STORAGE_DIR") or DEFAULT_LOCAL_DIR)
    if driver == "s3":
        raise NotImplementedError(
            "STORAGE_DRIVER=s3 (MinIO/S3) arrives in Phase 2. Use STORAGE_DRIVER=local for now."
        )
    raise ValueError(f"Unknown STORAGE_DRIVER: {driver!r} (expected 'local' or 's3')")
