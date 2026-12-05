"""Tests for core.codegen, /export endpoint, and the queue workers."""

import ast
import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import joblib
import pandas as pd
from fastapi.testclient import TestClient

from api.main import app
from core.automl import AutoMLEngine
from core.codegen import generate_export_bundle
from core.recipe import Recipe
from workers.hello_worker import HelloJob, make_processor, simulate_run
from workers.progress import InMemoryPublisher, RedisStreamPublisher, stream_key
from workers.train_worker import run_training_job


class _FakeRedis:
    def __init__(self) -> None:
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.xadd_kwargs: list[dict] = []
        self.expires: dict[str, int] = {}

    def xadd(self, key: str, fields: dict[str, str], **kwargs) -> bytes:
        stream = self.streams.setdefault(key, [])
        entry_id = f"1-{len(stream)}"
        stream.append((entry_id, fields))
        self.xadd_kwargs.append(kwargs)
        return entry_id.encode()

    def expire(self, key: str, ttl: int) -> None:
        self.expires[key] = ttl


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
    assert set(bundle) == {"predict.py", "pipeline.ipynb", "requirements.txt", "README.md", "Dockerfile"}
    assert "LightGBM.joblib" in bundle["predict.py"]
    assert "LightGBM.joblib" in bundle["pipeline.ipynb"]
    assert "LightGBM.joblib" in bundle["Dockerfile"]
    # Valid Python syntax
    ast.parse(bundle["predict.py"])
    # Valid nbformat 4 JSON
    nb = json.loads(bundle["pipeline.ipynb"])
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_exported_predict_script_runs_standalone_without_core(tmp_path):
    """Exported predict.py + .joblib must execute outside the Kortex repo (no `core` package)."""
    df = _toy_df()
    for label, recipe_dict in [
        ("empty", {"steps": []}),
        ("with_steps", {"steps": [{"id": "fill", "op": "impute", "columns": ["x1"], "strategy": "median"}]}),
    ]:
        work = tmp_path / label
        work.mkdir()
        recipe = Recipe.model_validate(recipe_dict)
        engine = AutoMLEngine(target_column="y", recipe=recipe, cv_folds=2, time_budget_sec=0.01)
        result = engine.train(df)
        model_name = result.recommended_model
        joblib.dump(engine.trained_models[model_name], work / f"{model_name}.joblib")

        bundle = generate_export_bundle(
            recipe,
            model_name=model_name,
            target_column="y",
            feature_names=result.feature_names,
            problem_type=result.problem_type,
        )
        (work / "predict.py").write_text(bundle["predict.py"], encoding="utf-8")
        df.drop(columns=["y"]).head(5).to_csv(work / "input.csv", index=False)

        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run(
            [sys.executable, "-P", str(work / "predict.py"), "input.csv", "predictions.csv"],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{label} failed: {proc.stderr}"
        out = pd.read_csv(work / "predictions.csv")
        assert len(out) == 5
        assert "y_pred" in out.columns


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


def _toy_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "x1": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85, 0.05, 0.95] * 3,
            "x2": [1.0, 2.0, 3.0, 4.0, 1.5, 3.5, 0.5, 4.5] * 3,
            "y": [0, 0, 1, 1, 0, 1, 0, 1] * 3,
        }
    )


def test_run_training_job_streams_events():
    publisher = InMemoryPublisher()
    summary = run_training_job(
        run_id="run-123",
        df=_toy_df(),
        target_column="y",
        publisher=publisher,
        cv_folds=3,
        time_budget_sec=0.01,
    )
    assert summary["type"] == "run.completed"
    assert summary["recommended_model"]
    types = [e["type"] for e in publisher.events["run-123"]]
    assert types[0] == "run.started"
    assert "run.model_complete" in types
    assert types[-1] == "run.completed"


def test_run_training_job_stops_when_cancelled():
    publisher = InMemoryPublisher()
    summary = run_training_job(
        run_id="run-c",
        df=_toy_df(),
        target_column="y",
        publisher=publisher,
        cv_folds=3,
        should_cancel=lambda: True,
    )
    assert summary["type"] == "run.cancelled"
    assert len(summary["leaderboard"]) == 1
    assert summary["leaderboard"][0]["status"] == "done"
    types = [e["type"] for e in publisher.events["run-c"]]
    assert types == ["run.started", "run.model_complete", "run.cancelled"]


def test_redis_stream_publisher_xadds_capped_entries():
    fake = _FakeRedis()
    entry_id = RedisStreamPublisher(fake, maxlen=50, ttl_seconds=60).publish(
        "r1", {"type": "run.started"}
    )
    key = stream_key("r1")
    assert key == "kortex:run:r1:events"
    assert entry_id == "1-0"
    assert json.loads(fake.streams[key][0][1]["data"]) == {"type": "run.started"}
    assert fake.xadd_kwargs[0] == {"maxlen": 50, "approximate": True}
    assert fake.expires[key] == 60


def test_hello_simulate_run_emits_full_lifecycle():
    publisher = InMemoryPublisher()
    simulate_run(HelloJob(run_id="h1", models=3, model_delay_sec=0), publisher)
    types = [e["type"] for e in publisher.events["h1"]]
    assert types == ["run.started"] + ["run.model_complete"] * 3 + ["run.completed"]


def test_processor_keeps_event_loop_free_during_blocking_work():
    """The long-.fit() trap: blocking work must not starve BullMQ's lock renewal.

    A ticker coroutine stands in for the lock-renewal loop. If the processor
    blocked the event loop, the ticker would barely run.
    """
    processor = make_processor(InMemoryPublisher())
    job = SimpleNamespace(data={"run_id": "h2", "models": 3, "model_delay_sec": 0.1})

    async def scenario() -> int:
        ticks = 0
        done = asyncio.Event()

        async def ticker() -> None:
            nonlocal ticks
            while not done.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        ticker_task = asyncio.create_task(ticker())
        result = await processor(job, "token")
        done.set()
        await ticker_task
        assert result["type"] == "run.completed"
        return ticks

    # ~0.3s of blocking work at a 10ms tick → ~30 ticks; blocked loop → ~1.
    assert asyncio.run(scenario()) >= 15
