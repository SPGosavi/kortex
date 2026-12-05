"""Queue job handlers: claim-check payload in, contract result out.

Pure and synchronous so they're testable without Redis. ``workers.main`` runs
them through BullMQ in a thread.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from core.ingestion import load_csv_bytes, load_excel_bytes
from core.leakage import detect_leakage
from core.profiling import profile_dataframe
from core.storage import ObjectStore
from workers.contracts import (
    CandidateResult,
    ProfileJob,
    ProfileResult,
    TrainJob,
    TrainResult,
)
from workers.progress import ProgressPublisher
from workers.train_worker import run_training_job


class UnreadableFileError(ValueError):
    """The stored file can't be parsed as a spreadsheet. Retrying won't help."""


def load_frame(
    store: ObjectStore, storage_key: str, filename: str, sheet_name: str | None = None
) -> pd.DataFrame:
    raw = store.get_bytes(storage_key)
    is_excel = filename.lower().endswith((".xlsx", ".xls"))
    try:
        df = load_excel_bytes(raw, sheet_name=sheet_name or 0) if is_excel else load_csv_bytes(raw)
    except Exception as exc:  # pandas/openpyxl raise many types; the user needs one message
        kind = "an Excel workbook" if is_excel else "a CSV file"
        raise UnreadableFileError(
            f"This file couldn't be read as {kind}. Open it in a spreadsheet app and save it "
            f"again{' as .xlsx, or export it as CSV' if is_excel else ' as CSV (UTF-8)'}."
        ) from exc
    if df.empty or len(df.columns) == 0:
        raise UnreadableFileError("This file has no rows or no columns to profile.")
    return df


def handle_profile(job: ProfileJob, store: ObjectStore) -> ProfileResult:
    df = load_frame(store, job.storage_key, job.filename, job.sheet_name)
    profile = profile_dataframe(df)
    return ProfileResult(
        row_count=profile.row_count,
        column_count=profile.column_count,
        profile=profile,
        leakage_warnings=detect_leakage(df, target_column=job.target_column),
    )


def handle_train(
    job: TrainJob,
    store: ObjectStore,
    publisher: ProgressPublisher,
    should_cancel: Callable[[], bool] | None = None,
) -> TrainResult:
    df = load_frame(store, job.storage_key, job.filename, job.sheet_name)
    if job.target_column not in df.columns:
        raise ValueError(f"Target column '{job.target_column}' not found in dataset")

    summary = run_training_job(
        run_id=job.run_id,
        df=df,
        target_column=job.target_column,
        publisher=publisher,
        problem_type=job.problem_type,
        primary_metric=job.primary_metric,
        recipe_dict=job.recipe,
        cv_folds=job.cv_folds,
        time_budget_sec=job.time_budget_sec,
        should_cancel=should_cancel,
        store=store,
    )
    if summary["type"] == "run.cancelled":
        return TrainResult(
            run_id=job.run_id,
            outcome="cancelled",
            problem_type=summary.get("problem_type"),
            primary_metric=summary.get("primary_metric"),
            recommended_model=summary.get("recommended_model") or None,
            feature_names=summary.get("feature_names") or [],
            class_labels=summary.get("class_labels"),
            candidates=[
                CandidateResult(
                    algorithm=entry["name"],
                    status=entry["status"],
                    primary_metric=entry["primary_metric"],
                    primary_score=entry["primary_score"],
                    cv_scores=entry["cv_scores"],
                    metrics=entry["metrics"],
                    train_seconds=entry["train_seconds"],
                    error=entry["error"],
                    artifact_key=entry.get("artifact_key"),
                    is_recommended=entry["is_recommended"],
                )
                for entry in summary.get("leaderboard", [])
            ],
            feature_importance=summary.get("feature_importance") or [],
        )

    return TrainResult(
        run_id=job.run_id,
        outcome="completed",
        problem_type=summary["problem_type"],
        primary_metric=summary["primary_metric"],
        recommended_model=summary["recommended_model"] or None,
        feature_names=summary["feature_names"],
        class_labels=summary["class_labels"],
        candidates=[
            CandidateResult(
                algorithm=entry["name"],
                status=entry["status"],
                primary_metric=entry["primary_metric"],
                primary_score=entry["primary_score"],
                cv_scores=entry["cv_scores"],
                metrics=entry["metrics"],
                train_seconds=entry["train_seconds"],
                error=entry["error"],
                artifact_key=entry.get("artifact_key"),
                is_recommended=entry["is_recommended"],
            )
            for entry in summary["leaderboard"]
        ],
        feature_importance=summary["feature_importance"],
    )
