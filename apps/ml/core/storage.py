"""Object storage for uploaded datasets and model artifacts.

Jobs carry only a storage key (claim-check, ADR-004); workers load the bytes
through an ``ObjectStore``. ``STORAGE_DRIVER`` picks the backend:

- ``local`` (default): files under ``LOCAL_STORAGE_DIR`` (default ``<repo>/.data/storage``).
  Docker-free development.
- ``s3``: S3-compatible object storage (Supabase Storage, Cloudflare R2, MinIO, AWS S3).

Key layout, shared with the BFF: ``datasets/{dataset_id}/{filename}``,
``models/{run_id}/{algorithm}.joblib``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Protocol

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


class S3Store:
    """S3-compatible ObjectStore (Supabase Storage, R2, MinIO, AWS S3)."""

    def __init__(
        self,
        bucket: str,
        *,
        endpoint_url: str | None = None,
        region_name: str = "us-east-1",
        access_key: str | None = None,
        secret_key: str | None = None,
        force_path_style: bool | None = None,
        client: Any = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3_BUCKET must be set when STORAGE_DRIVER=s3")
        self.bucket = bucket
        if client is not None:
            self._client = client
            return

        import boto3
        from botocore.config import Config

        use_path = bool(endpoint_url) if force_path_style is None else force_path_style
        cfg = Config(s3={"addressing_style": "path" if use_path else "auto"})
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint_url or None,
            region_name=region_name or "us-east-1",
            aws_access_key_id=access_key or None,
            aws_secret_access_key=secret_key or None,
            config=cfg,
        )

    def put_bytes(self, key: str, data: bytes) -> None:
        self._client.put_object(Bucket=self.bucket, Key=validate_key(key), Body=data)

    def get_bytes(self, key: str) -> bytes:
        from botocore.exceptions import ClientError

        valid = validate_key(key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=valid)
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"NoSuchKey", "404", "NotFound"}:
                raise FileNotFoundError(valid) from exc
            raise
        return resp["Body"].read()

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        valid = validate_key(key)
        try:
            self._client.head_object(Bucket=self.bucket, Key=valid)
            return True
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NotFound", "NoSuchKey"}:
                return False
            raise


def store_from_env(env: Mapping[str, str] = os.environ) -> ObjectStore:
    driver = env.get("STORAGE_DRIVER", "local").lower()
    if driver == "local":
        return LocalFileStore(env.get("LOCAL_STORAGE_DIR") or DEFAULT_LOCAL_DIR)
    if driver == "s3":
        raw_path = env.get("S3_FORCE_PATH_STYLE")
        force_path = (
            raw_path.strip().lower() in {"1", "true", "yes"}
            if raw_path and raw_path.strip()
            else None
        )
        return S3Store(
            bucket=env.get("S3_BUCKET", "").strip(),
            endpoint_url=env.get("S3_ENDPOINT", "").strip() or None,
            region_name=env.get("S3_REGION", "us-east-1").strip() or "us-east-1",
            access_key=env.get("S3_ACCESS_KEY", "").strip() or None,
            secret_key=env.get("S3_SECRET_KEY", "").strip() or None,
            force_path_style=force_path,
        )
    raise ValueError(f"Unknown STORAGE_DRIVER: {driver!r} (expected 'local' or 's3')")
