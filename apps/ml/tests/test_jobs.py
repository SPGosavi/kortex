"""Tests for the claim-check job handlers and BullMQ processors (no Redis needed)."""

import asyncio
import io
import json
import math
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from bullmq import UnrecoverableError

from core.storage import LocalFileStore, dataset_key
from workers.contracts import CONTRACTS, ProfileJob, TrainJob, TrainResult
from workers.jobs import handle_profile, handle_train
from workers.main import make_profile_processor, make_train_processor
from workers.progress import InMemoryPublisher, to_jsonable


def _toy_csv() -> bytes:
    rng = np.random.default_rng(0)
    n = 60
    x1 = rng.normal(size=n)
    df = pd.DataFrame(
        {
            "row_id": range(n),
            "x1": x1,
            "x2": rng.normal(size=n),
            "segment": rng.choice(["a", "b", "c"], size=n),
            "churn": (x1 > 0).astype(int),
        }
    )
    return df.to_csv(index=False).encode()


@pytest.fixture
def store(tmp_path):
    s = LocalFileStore(tmp_path)
    s.put_bytes(dataset_key("ds_1", "toy.csv"), _toy_csv())
    return s


def _strict_json(obj) -> dict:
    return json.loads(json.dumps(obj, allow_nan=False))


def test_handle_profile_returns_contract(store):
    job = ProfileJob(
        data_source_id="ds_1",
        storage_key=dataset_key("ds_1", "toy.csv"),
        filename="toy.csv",
        target_column="churn",
    )
    result = handle_profile(job, store)
    assert result.row_count == 60
    assert result.column_count == 5
    assert any(w.column == "row_id" for w in result.leakage_warnings)
    _strict_json(to_jsonable(result.model_dump(mode="json")))


def test_handle_train_saves_artifacts_and_returns_contract(store):
    publisher = InMemoryPublisher()
    job = TrainJob(
        run_id="run_1",
        storage_key=dataset_key("ds_1", "toy.csv"),
        filename="toy.csv",
        target_column="churn",
        recipe={"steps": [{"id": "drop-id", "op": "drop_columns", "columns": ["row_id"]}]},
        cv_folds=3,
        time_budget_sec=1,
    )
    result = handle_train(job, store, publisher)

    assert result.outcome == "completed"
    assert result.recommended_model
    done = [c for c in result.candidates if c.status == "done"]
    assert done and all(c.artifact_key for c in done)
    assert sum(c.is_recommended for c in result.candidates) == 1
    assert result.feature_importance

    pipeline = joblib.load(io.BytesIO(store.get_bytes(done[0].artifact_key)))
    assert hasattr(pipeline, "predict")

    _strict_json(to_jsonable(result.model_dump(mode="json")))
    types = [e["type"] for e in publisher.events["run_1"]]
    assert types[0] == "run.started" and types[-1] == "run.completed"


def test_handle_train_rejects_unknown_target(store):
    job = TrainJob(
        run_id="run_2",
        storage_key=dataset_key("ds_1", "toy.csv"),
        filename="toy.csv",
        target_column="nope",
    )
    with pytest.raises(ValueError):
        handle_train(job, store, InMemoryPublisher())


def test_processors_mark_bad_input_unrecoverable(store):
    profile = make_profile_processor(store)
    train = make_train_processor(store, InMemoryPublisher(), sync_redis=None)

    with pytest.raises(UnrecoverableError):
        asyncio.run(profile(SimpleNamespace(data={"unexpected": 1}), "t"))

    # A file that only pretends to be Excel: a readable message, and no retries.
    store.put_bytes("datasets/bad/broken.xlsx", b"not a workbook\n" * 10)
    broken = {"data_source_id": "bad", "storage_key": "datasets/bad/broken.xlsx", "filename": "broken.xlsx"}
    with pytest.raises(UnrecoverableError, match="couldn't be read as an Excel workbook"):
        asyncio.run(profile(SimpleNamespace(data=broken), "t"))
    missing = {
        "run_id": "r",
        "storage_key": "datasets/missing/x.csv",
        "filename": "x.csv",
        "target_column": "y",
    }
    with pytest.raises(UnrecoverableError):
        asyncio.run(train(SimpleNamespace(data=missing), "t"))


def test_train_processor_returns_strict_json(store):
    train = make_train_processor(store, InMemoryPublisher(), sync_redis=None)
    data = {
        "run_id": "run_3",
        "storage_key": dataset_key("ds_1", "toy.csv"),
        "filename": "toy.csv",
        "target_column": "churn",
        "cv_folds": 2,
        "time_budget_sec": 0.5,
    }
    out = asyncio.run(train(SimpleNamespace(data=data), "t"))
    TrainResult.model_validate(_strict_json(out))


def test_to_jsonable_strips_non_finite_and_numpy():
    out = to_jsonable({"a": float("nan"), "b": [np.float64(1.5), -math.inf], "c": np.int64(3)})
    assert out == {"a": None, "b": [1.5, None], "c": 3}


def test_contracts_export_json_schema():
    for model in CONTRACTS.values():
        schema = model.model_json_schema()
        assert schema["type"] == "object"


def test_committed_contract_schema_is_up_to_date():
    """Fails when workers/contracts.py changes without re-running the exporter."""
    from scripts.export_contracts import OUT, build_schema

    committed = json.loads(OUT.read_text(encoding="utf-8"))
    assert committed == json.loads(json.dumps(build_schema())), (
        "Run: uv run python -m scripts.export_contracts && "
        "pnpm --filter @kortex/contracts generate"
    )
