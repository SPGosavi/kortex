"""Tests for core.codegen, /export endpoint, and workers.train_worker."""

import ast
import json

import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from core.codegen import generate_export_bundle
from core.recipe import Recipe
from workers.train_worker import run_training_job


class _FakeRedis:
    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.published: list[tuple[str, str]] = []

    def rpush(self, key: str, value: str) -> None:
        self.lists.setdefault(key, []).append(value)

    def expire(self, _key: str, _ttl: int) -> None:
        pass

    def publish(self, channel: str, message: str) -> None:
        self.published.append((channel, message))


def test_generate_export_bundle_produces_valid_code_and_notebook():
    recipe = Recipe.model_validate(
        {"steps": [{"id": "drop-id", "op": "drop_columns", "columns": ["id"]}]}
    )
    bundle = generate_export_bundle(
        recipe,
        model_name="LightGBM",
        target_column="churn",
        feature_names=["tenure", "monthly_price"],
        problem_type="classification",
    )
    assert set(bundle) == {"predict.py", "pipeline.ipynb", "requirements.txt", "README.md"}
    # Valid Python syntax
    ast.parse(bundle["predict.py"])
    # Valid nbformat 4 JSON
    nb = json.loads(bundle["pipeline.ipynb"])
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_export_endpoint():
    client = TestClient(app)
    r = client.post(
        "/export",
        json={
            "recipe": {"steps": []},
            "model_name": "RandomForest",
            "target_column": "y",
            "feature_names": ["a", "b"],
            "problem_type": "regression",
        },
    )
    assert r.status_code == 200
    assert "predict.py" in r.json()
    assert "pipeline.ipynb" in r.json()


def test_run_training_job_streams_events_to_redis():
    df = pd.DataFrame(
        {
            "x1": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.05, 0.95] * 3,
            "x2": [1.0, 2.0, 3.0, 4.0, 1.5, 3.5, 0.5, 4.5] * 3,
            "y": [0, 0, 1, 1, 0, 1, 0, 1] * 3,
        }
    )
    fake = _FakeRedis()
    summary = run_training_job(
        run_id="run-123",
        df=df,
        target_column="y",
        redis_client=fake,
        cv_folds=3,
        time_budget_sec=0.01,
    )
    assert summary["type"] == "completed"
    assert summary["recommended_model"]
    events = [json.loads(raw) for raw in fake.lists["kortex:run:run-123:history"]]
    types = [e["type"] for e in events]
    assert types[0] == "started"
    assert "model_complete" in types
    assert types[-1] == "completed"
    assert len(fake.published) == len(events)
