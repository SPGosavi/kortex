"""Tests for the thin FastAPI layer in api.main."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_profile_endpoint_csv():
    csv_bytes = b"id,region,price,churn\n1,North,$10,0\n2,South,$20,1\n3,North,$15,0\n"
    r = client.post(
        "/profile",
        files={"file": ("sample.csv", csv_bytes, "text/csv")},
        data={"target_column": "churn"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["profile"]["row_count"] == 3
    assert body["profile"]["column_count"] == 4


def test_recipe_validate_and_apply():
    r = client.post(
        "/recipe/validate",
        json={
            "recipe": {"steps": [{"id": "d", "op": "drop_columns", "columns": ["id"]}]},
            "columns": ["id", "x", "y"],
            "target_column": "y",
        },
    )
    assert r.status_code == 200
    assert r.json() == []

    r2 = client.post(
        "/recipe/apply",
        json={
            "recipe": {"steps": [{"id": "d", "op": "drop_columns", "columns": ["id"]}]},
            "rows": [{"id": 1, "x": 10}, {"id": 2, "x": 20}],
        },
    )
    assert r2.status_code == 200
    assert r2.json()["columns"] == ["x"]


def test_train_endpoint_iris():
    path = Path(__file__).resolve().parents[3] / "dataset" / "Iris.csv"
    if not path.exists():
        pytest.skip("Iris.csv not found")
    df = pd.read_csv(path)
    r = client.post(
        "/train",
        json={
            "rows": df.to_dict(orient="records"),
            "target_column": "Species",
            "recipe": {
                "steps": [{"id": "drop-id", "op": "drop_columns", "columns": ["Id"]}]
            },
            "cv_folds": 3,
            "time_budget_sec": 0.01,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["problem_type"] == "classification"
    assert len(body["leaderboard"]) >= 1
    assert len(body["feature_importance"]) == 5
    by_feat = {fi["feature"]: fi["importance"] for fi in body["feature_importance"]}
    assert by_feat["Id"] == 0.0
