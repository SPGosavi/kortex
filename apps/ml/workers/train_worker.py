"""RQ worker task for AutoML training with Redis pub/sub progress streaming."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from core.automl import AutoMLEngine, ModelResult, ProblemType
from core.recipe import Recipe


def _publish_event(redis_client: Any, run_id: str, event: dict[str, Any]) -> None:
    """Publish a progress event and append it to the replay list for Last-Event-ID."""
    payload = json.dumps(event)
    channel = f"kortex:run:{run_id}:events"
    history_key = f"kortex:run:{run_id}:history"
    redis_client.rpush(history_key, payload)
    redis_client.expire(history_key, 86400)
    redis_client.publish(channel, payload)


def run_training_job(
    *,
    run_id: str,
    df: pd.DataFrame,
    target_column: str,
    redis_client: Any,
    problem_type: ProblemType | None = None,
    primary_metric: str | None = None,
    recipe_dict: dict[str, Any] | None = None,
    cv_folds: int = 5,
    time_budget_sec: float | None = None,
) -> dict[str, Any]:
    """Execute AutoMLEngine and stream per-model leaderboard updates to Redis."""
    recipe = Recipe.model_validate(recipe_dict) if recipe_dict else None

    _publish_event(redis_client, run_id, {"type": "started", "run_id": run_id})

    def _on_model(res: ModelResult) -> None:
        _publish_event(
            redis_client,
            run_id,
            {
                "type": "model_complete",
                "run_id": run_id,
                "name": res.name,
                "status": res.status,
                "primary_metric": res.primary_metric,
                "primary_score": res.primary_score if res.status == "done" else None,
                "train_seconds": res.train_seconds,
                "error": res.error,
            },
        )

    try:
        engine = AutoMLEngine(
            target_column=target_column,
            problem_type=problem_type,
            primary_metric=primary_metric,
            recipe=recipe,
            cv_folds=cv_folds,
            time_budget_sec=time_budget_sec,
            on_model_complete=_on_model,
        )
        result = engine.train(df)
        summary = {
            "type": "completed",
            "run_id": run_id,
            "problem_type": result.problem_type,
            "primary_metric": result.primary_metric,
            "recommended_model": result.recommended_model,
            "leaderboard": result.leaderboard,
        }
        _publish_event(redis_client, run_id, summary)
        return summary
    except Exception as exc:
        _publish_event(
            redis_client,
            run_id,
            {"type": "failed", "run_id": run_id, "error": str(exc)},
        )
        raise
