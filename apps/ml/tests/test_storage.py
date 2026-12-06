"""Tests for core.storage."""

import pytest
from botocore.exceptions import ClientError

from core.storage import (
    DEFAULT_LOCAL_DIR,
    LocalFileStore,
    S3Store,
    dataset_key,
    store_from_env,
    validate_key,
)


def test_local_store_roundtrip(tmp_path):
    store = LocalFileStore(tmp_path)
    key = dataset_key("ds_1", "iris.csv")
    assert not store.exists(key)
    store.put_bytes(key, b"a,b\n1,2\n")
    assert store.exists(key)
    assert store.get_bytes(key) == b"a,b\n1,2\n"
    assert (tmp_path / "datasets" / "ds_1" / "iris.csv").is_file()
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize(
    "key",
    ["", "../secret", "datasets/../../x", "/abs/path", "a//b", "a/./b", "a\\b", "C:/x", "a/b/"],
)
def test_validate_key_rejects_unsafe_keys(key):
    with pytest.raises(ValueError):
        validate_key(key)


def test_store_from_env(tmp_path):
    store = store_from_env({"STORAGE_DRIVER": "local", "LOCAL_STORAGE_DIR": str(tmp_path)})
    assert isinstance(store, LocalFileStore)
    assert store.root == tmp_path.resolve()

    default = store_from_env({})
    assert isinstance(default, LocalFileStore)
    assert default.root == DEFAULT_LOCAL_DIR.resolve()

    with pytest.raises(ValueError, match="S3_BUCKET"):
        store_from_env({"STORAGE_DRIVER": "s3"})
    s3_store = store_from_env(
        {"STORAGE_DRIVER": "s3", "S3_BUCKET": "kortex-artifacts", "S3_ENDPOINT": "http://localhost:9000"}
    )
    assert isinstance(s3_store, S3Store)
    assert s3_store.bucket == "kortex-artifacts"
    with pytest.raises(ValueError):
        store_from_env({"STORAGE_DRIVER": "ftp"})


def test_s3_store_roundtrip_and_missing():
    objects: dict[str, bytes] = {}

    class _Body:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

    class _FakeS3:
        def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
            objects[f"{Bucket}/{Key}"] = Body

        def get_object(self, *, Bucket: str, Key: str) -> dict:
            full = f"{Bucket}/{Key}"
            if full not in objects:
                raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            return {"Body": _Body(objects[full])}

        def head_object(self, *, Bucket: str, Key: str) -> dict:
            if f"{Bucket}/{Key}" not in objects:
                raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
            return {}

    store = S3Store("test-bucket", client=_FakeS3())
    key = dataset_key("ds_1", "iris.csv")
    assert not store.exists(key)
    with pytest.raises(FileNotFoundError):
        store.get_bytes(key)
    store.put_bytes(key, b"a,b\n1,2\n")
    assert store.exists(key)
    assert store.get_bytes(key) == b"a,b\n1,2\n"
