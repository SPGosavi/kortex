"""AutoML training job with per-model progress streamed through a ProgressPublisher."""

from __future__ import annotations

import io
from collections.abc import Callable
from typing import Any

import joblib
import pandas as pd

from core.automl import AutoMLEngine, ModelResult, ProblemType
from core.automl.explain import explain_model
from core.recipe import Recipe
from core.storage import ObjectStore, validate_key
from workers.progress import ProgressPublisher, to_jsonable


class RunCancelled(Exception):
    """Raised from the progress callback to stop training between models."""


def model_artifact_key(run_id: str, algorithm: str) -> str:
    return validate_key(f"models/{run_id}/{algorithm}.joblib")


def _save_artifact(store: ObjectStore, key: str, pipeline: Any) -> None:
    buf = io.BytesIO()
    joblib.dump(pipeline, buf)
    store.put_bytes(key, buf.getvalue())


def _feature_importance(engine: AutoMLEngine, model_name: str) -> list[dict[str, Any]]:
    pipeline = engine.trained_models.get(model_name)
    if pipeline is None or engine.last_result is None or engine.train_X is None:
        return []
    return [
        fi.model_dump()
        for fi in explain_model(
            pipeline,
            engine.train_X,
            engine.train_y,
            problem_type=engine.last_result.problem_type,
        )
    ]


def run_training_job(
    *,
    run_id: str,
    df: pd.DataFrame,
    target_column: str,
    publisher: ProgressPublisher,
    problem_type: ProblemType | None = None,
    primary_metric: str | None = None,
    recipe_dict: dict[str, Any] | None = None,
    cv_folds: int = 5,
    time_budget_sec: float | None = None,
    should_cancel: Callable[[], bool] | None = None,
    store: ObjectStore | None = None,
) -> dict[str, Any]:
    """Execute AutoMLEngine and publish per-model leaderboard updates.

    With a ``store``, every successfully trained pipeline is saved under
    ``models/{run_id}/{algorithm}.joblib`` and permutation importance is computed
    for the recommended model.

    Blocking and CPU-bound: queue workers must call this via ``asyncio.to_thread``
    (or a process pool) so BullMQ can keep renewing the job lock.
    """
    recipe = Recipe.model_validate(recipe_dict) if recipe_dict else None

    publisher.publish(run_id, {"type": "run.started", "run_id": run_id})
    completed_results: list[ModelResult] = []

    def _on_model(res: ModelResult) -> None:
        completed_results.append(res)
        publisher.publish(
            run_id,
            {
                "type": "run.model_complete",
                "run_id": run_id,
                "name": res.name,
                "status": res.status,
                "primary_metric": res.primary_metric,
                "primary_score": res.primary_score if res.status == "done" else None,
                "train_seconds": res.train_seconds,
                "error": res.error,
            },
        )
        if should_cancel is not None and should_cancel():
            raise RunCancelled(run_id)

    engine = AutoMLEngine(
        target_column=target_column,
        problem_type=problem_type,
        primary_metric=primary_metric,
        recipe=recipe,
        cv_folds=cv_folds,
        time_budget_sec=time_budget_sec,
        on_model_complete=_on_model,
    )
    try:
        result = engine.train(df)
        leaderboard = result.leaderboard
        feature_importance: list[dict[str, Any]] = []
        if store is not None:
            for entry in leaderboard:
                pipeline = engine.trained_models.get(entry["name"])
                if entry["status"] == "done" and pipeline is not None:
                    key = model_artifact_key(run_id, entry["name"])
                    _save_artifact(store, key, pipeline)
                    entry["artifact_key"] = key
            if result.recommended_model:
                feature_importance = _feature_importance(engine, result.recommended_model)
    except RunCancelled:
        metric = (
            completed_results[0].primary_metric
            if completed_results
            else (primary_metric or ("r2" if engine.problem_type == "regression" else "f1_macro"))
        )
        lower_is_better = metric in ("mae", "rmse", "mape")
        done = sorted(
            [c for c in completed_results if c.status == "done"],
            key=lambda c: c.primary_score,
            reverse=not lower_is_better,
        )
        failed = [c for c in completed_results if c.status != "done"]
        ordered = done + failed
        recommended = done[0].name if done else ""
        partial_leaderboard = []
        for c in ordered:
            entry: dict[str, Any] = {
                "name": c.name,
                "primary_metric": c.primary_metric,
                "primary_score": c.primary_score,
                "cv_scores": c.cv_scores,
                "metrics": c.metrics,
                "train_seconds": c.train_seconds,
                "status": c.status,
                "error": c.error,
                "is_recommended": c.name == recommended,
            }
            if store is not None and c.status == "done" and c.pipeline is not None:
                key = model_artifact_key(run_id, c.name)
                _save_artifact(store, key, c.pipeline)
                entry["artifact_key"] = key
            partial_leaderboard.append(entry)

        summary = to_jsonable(
            {
                "type": "run.cancelled",
                "run_id": run_id,
                "problem_type": engine.problem_type,
                "primary_metric": metric if completed_results else None,
                "recommended_model": recommended or None,
                "feature_names": engine.feature_names,
                "class_labels": engine.class_labels,
                "leaderboard": partial_leaderboard,
                "feature_importance": [],
            }
        )
        publisher.publish(run_id, {"type": "run.cancelled", "run_id": run_id})
        return summary
    except Exception as exc:
        publisher.publish(run_id, {"type": "run.failed", "run_id": run_id, "error": str(exc)})
        raise

    summary = to_jsonable(
        {
            "type": "run.completed",
            "run_id": run_id,
            "problem_type": result.problem_type,
            "primary_metric": result.primary_metric,
            "recommended_model": result.recommended_model,
            "feature_names": result.feature_names,
            "class_labels": result.class_labels,
            "leaderboard": leaderboard,
            "feature_importance": feature_importance,
        }
    )
    publisher.publish(run_id, summary)
    return summary
