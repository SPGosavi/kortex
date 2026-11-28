"""AutoML training job with per-model progress streamed through a ProgressPublisher."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd

from core.automl import AutoMLEngine, ModelResult, ProblemType
from core.recipe import Recipe
from workers.progress import ProgressPublisher


class RunCancelled(Exception):
    """Raised from the progress callback to stop training between models."""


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
) -> dict[str, Any]:
    """Execute AutoMLEngine and publish per-model leaderboard updates.

    Blocking and CPU-bound: queue workers must call this via ``asyncio.to_thread``
    (or a process pool) so BullMQ can keep renewing the job lock.
    """
    recipe = Recipe.model_validate(recipe_dict) if recipe_dict else None

    publisher.publish(run_id, {"type": "run.started", "run_id": run_id})

    def _on_model(res: ModelResult) -> None:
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
    except RunCancelled:
        summary = {"type": "run.cancelled", "run_id": run_id}
        publisher.publish(run_id, summary)
        return summary
    except Exception as exc:
        publisher.publish(run_id, {"type": "run.failed", "run_id": run_id, "error": str(exc)})
        raise

    summary = {
        "type": "run.completed",
        "run_id": run_id,
        "problem_type": result.problem_type,
        "primary_metric": result.primary_metric,
        "recommended_model": result.recommended_model,
        "leaderboard": result.leaderboard,
    }
    publisher.publish(run_id, summary)
    return summary
