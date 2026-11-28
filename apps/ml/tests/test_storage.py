"""Tests for core.storage."""

import pytest

from core.storage import (
    DEFAULT_LOCAL_DIR,
    LocalFileStore,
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

    with pytest.raises(NotImplementedError):
        store_from_env({"STORAGE_DRIVER": "s3"})
    with pytest.raises(ValueError):
        store_from_env({"STORAGE_DRIVER": "ftp"})
