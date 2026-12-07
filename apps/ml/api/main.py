"""Thin FastAPI layer over Kortex core/."""

from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager, suppress
from typing import Annotated, Any

import joblib
import openpyxl
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from core.automl import AutoMLEngine, ProblemType, propose_auto_features
from core.automl.explain import FeatureImportance, explain_model
from core.codegen import generate_export_bundle
from core.ingestion import load_csv_bytes, load_excel_bytes
from core.leakage import LeakageWarning, detect_leakage
from core.profiling import DatasetProfile, profile_dataframe
from core.recipe import Recipe, ValidationIssue
from core.recipe.ops import apply_reshape_steps, fit_step, transform_step
from core.storage import store_from_env
from core.web_import import extract_html_table_from_url


@asynccontextmanager
async def lifespan(_app: FastAPI):
    embed = os.getenv("EMBED_WORKER", "").strip().lower() in {"1", "true", "yes"}
    if not embed:
        yield
        return

    from workers.main import close_workers, start_workers

    workers, sync_redis = await start_workers()
    try:
        yield
    finally:
        await close_workers(workers, sync_redis)


app = FastAPI(title="Kortex ML Service", version="0.1.0", lifespan=lifespan)


def _parse_upload(filename: str | None, raw: bytes, sheet_name: str | None = None) -> pd.DataFrame:
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xls")):
        return load_excel_bytes(raw, sheet_name=sheet_name or 0)
    return load_csv_bytes(raw)


class ProfileResponse(BaseModel):
    profile: DatasetProfile
    leakage_warnings: list[LeakageWarning]


class ValidateRecipeRequest(BaseModel):
    recipe: Recipe
    columns: list[str]
    target_column: str | None = None


class ApplyRecipeRequest(BaseModel):
    recipe: Recipe
    rows: list[dict[str, Any]]


class TrainJsonRequest(BaseModel):
    rows: list[dict[str, Any]]
    target_column: str
    problem_type: ProblemType | None = None
    primary_metric: str | None = None
    recipe: Recipe | None = None
    cv_folds: int = 5
    time_budget_sec: float | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "kortex-ml"}


@app.post("/profile", response_model=ProfileResponse)
async def profile_upload(
    file: Annotated[UploadFile, File()],
    target_column: str | None = Form(default=None),
    sheet_name: str | None = Form(default=None),
) -> ProfileResponse:
    raw = await file.read()
    try:
        df = _parse_upload(file.filename, raw, sheet_name=sheet_name)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {exc}") from exc

    return ProfileResponse(
        profile=profile_dataframe(df),
        leakage_warnings=detect_leakage(df, target_column=target_column),
    )


@app.post("/recipe/validate", response_model=list[ValidationIssue])
def validate_recipe(req: ValidateRecipeRequest) -> list[ValidationIssue]:
    return req.recipe.validate_against_dataset(
        columns=req.columns, target_column=req.target_column
    )


@app.post("/recipe/apply")
def apply_recipe_preview(req: ApplyRecipeRequest) -> dict[str, Any]:
    df = pd.DataFrame(req.rows)
    out = apply_reshape_steps(df, req.recipe)
    for step in req.recipe.transform_steps:
        state = fit_step(out, step)
        out = transform_step(out, step, state)
    return {
        "columns": list(out.columns),
        "row_count": len(out),
        "rows": out.head(100).where(out.notna(), None).to_dict(orient="records"),
    }


@app.post("/train")
def train_json(req: TrainJsonRequest) -> dict[str, Any]:
    df = pd.DataFrame(req.rows)
    if req.target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target '{req.target_column}' not in columns")

    engine = AutoMLEngine(
        target_column=req.target_column,
        problem_type=req.problem_type,
        primary_metric=req.primary_metric,
        recipe=req.recipe,
        cv_folds=req.cv_folds,
        time_budget_sec=req.time_budget_sec,
    )
    result = engine.train(df)

    importances: list[FeatureImportance] = []
    if result.recommended_model and result.recommended_model in engine.trained_models:
        importances = explain_model(
            engine.trained_models[result.recommended_model],
            engine.train_X,
            engine.train_y,
            problem_type=result.problem_type,
        )

    return {
        "problem_type": result.problem_type,
        "target_column": result.target_column,
        "primary_metric": result.primary_metric,
        "recommended_model": result.recommended_model,
        "feature_names": result.feature_names,
        "class_labels": result.class_labels,
        "leaderboard": result.leaderboard,
        "feature_importance": [fi.model_dump() for fi in importances],
    }


class ExportRequest(BaseModel):
    recipe: Recipe
    model_name: str
    target_column: str
    feature_names: list[str]
    problem_type: ProblemType


@app.post("/export")
def export_bundle(req: ExportRequest) -> dict[str, str]:
    return generate_export_bundle(
        req.recipe,
        model_name=req.model_name,
        target_column=req.target_column,
        feature_names=req.feature_names,
        problem_type=req.problem_type,
    )


class PredictRequest(BaseModel):
    artifact_key: str
    rows: list[dict[str, Any]]
    feature_names: list[str] | None = None
    class_labels: list[str] | None = None


@app.post("/predict")
def predict_rows(req: PredictRequest) -> dict[str, Any]:
    if not req.rows:
        raise HTTPException(status_code=400, detail="At least one row is required")
    store = store_from_env()
    try:
        raw = store.get_bytes(req.artifact_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Model artifact not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pipeline = joblib.load(io.BytesIO(raw))
    df = pd.DataFrame(req.rows)
    if req.feature_names:
        for col in req.feature_names:
            if col not in df.columns:
                df[col] = None
        df = df[req.feature_names]

    preds = pipeline.predict(df)
    predictions: list[Any] = []
    for raw_p in preds:
        p = raw_p.item() if hasattr(raw_p, "item") else raw_p
        if req.class_labels and isinstance(p, (int, float)) and not isinstance(p, bool) and 0 <= int(p) < len(req.class_labels):
            predictions.append(req.class_labels[int(p)])
        else:
            predictions.append(p)

    probabilities: list[dict[str, float]] | None = None
    if hasattr(pipeline, "predict_proba"):
        with suppress(AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
            probs = pipeline.predict_proba(df)
            labels = req.class_labels or [str(i) for i in range(probs.shape[1])]
            probabilities = [
                {str(labels[i]): float(row[i]) for i in range(min(len(labels), len(row)))}
                for row in probs
            ]

    return {"predictions": predictions, "probabilities": probabilities}


def _load_stored_dataframe(storage_key: str, filename: str, sheet_name: str | None) -> pd.DataFrame:
    store = store_from_env()
    try:
        raw = store.get_bytes(storage_key)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Dataset file not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _parse_upload(filename, raw, sheet_name=sheet_name)


def _df_records(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    head = df.head(limit)
    return head.where(head.notna(), None).to_dict(orient="records")


@app.post("/sheets")
async def list_excel_sheets(file: Annotated[UploadFile, File()]) -> dict[str, list[str]]:
    raw = await file.read()
    try:
        wb = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
        sheets = list(wb.sheetnames)
        wb.close()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read Excel sheets: {exc}") from exc
    return {"sheets": sheets}


class DatasetPreviewRequest(BaseModel):
    storage_key: str
    filename: str
    sheet_name: str | None = None
    recipe: Recipe | None = None
    limit: int = 25


@app.post("/dataset/preview")
def preview_dataset(req: DatasetPreviewRequest) -> dict[str, Any]:
    df = _load_stored_dataframe(req.storage_key, req.filename, req.sheet_name)
    before_columns = [str(c) for c in df.columns]
    before_row_count = len(df)
    before_rows = _df_records(df, req.limit)

    if req.recipe is None or not req.recipe.steps:
        return {
            "before_columns": before_columns,
            "before_row_count": before_row_count,
            "before_rows": before_rows,
            "after_columns": before_columns,
            "after_row_count": before_row_count,
            "after_rows": before_rows,
            "issues": [],
        }

    issues = req.recipe.validate_against_dataset(columns=before_columns)
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        return {
            "before_columns": before_columns,
            "before_row_count": before_row_count,
            "before_rows": before_rows,
            "after_columns": before_columns,
            "after_row_count": before_row_count,
            "after_rows": before_rows,
            "issues": [i.model_dump() for i in issues],
        }

    out = apply_reshape_steps(df, req.recipe)
    for step in req.recipe.transform_steps:
        state = fit_step(out, step)
        out = transform_step(out, step, state)

    return {
        "before_columns": before_columns,
        "before_row_count": before_row_count,
        "before_rows": before_rows,
        "after_columns": [str(c) for c in out.columns],
        "after_row_count": len(out),
        "after_rows": _df_records(out, req.limit),
        "issues": [i.model_dump() for i in issues],
    }


class DatasetExploreRequest(BaseModel):
    storage_key: str
    filename: str
    sheet_name: str | None = None
    target_column: str | None = None
    recipe: Recipe | None = None


@app.post("/dataset/explore")
def explore_dataset(req: DatasetExploreRequest) -> dict[str, Any]:
    df = _load_stored_dataframe(req.storage_key, req.filename, req.sheet_name)
    if req.recipe and req.recipe.steps:
        issues = req.recipe.validate_against_dataset(columns=[str(c) for c in df.columns])
        if not any(i.severity == "error" for i in issues):
            df = apply_reshape_steps(df, req.recipe)
            for step in req.recipe.transform_steps:
                state = fit_step(df, step)
                df = transform_step(df, step, state)

    num_cols = [str(c) for c in df.select_dtypes(include="number").columns][:12]
    correlation: dict[str, Any] = {"columns": [], "matrix": []}
    if len(num_cols) >= 2:
        corr_df = df[num_cols].corr().fillna(0.0)
        correlation = {
            "columns": num_cols,
            "matrix": [[round(float(v), 3) for v in row] for row in corr_df.to_numpy()],
        }

    target_relations: list[dict[str, Any]] = []
    if req.target_column and req.target_column in df.columns:
        target_s = df[req.target_column]
        is_num_target = pd.api.types.is_numeric_dtype(target_s) and target_s.nunique(dropna=True) > 15
        for col in num_cols:
            if col == req.target_column:
                continue
            if is_num_target:
                val = df[[col, req.target_column]].corr().iloc[0, 1]
                score = 0.0 if pd.isna(val) else float(val)
                target_relations.append(
                    {
                        "column": col,
                        "kind": "correlation",
                        "score": round(score, 3),
                        "groups": [],
                    }
                )
            else:
                grouped = (
                    df[[col, req.target_column]]
                    .dropna()
                    .groupby(req.target_column, observed=True)[col]
                    .mean()
                    .head(8)
                )
                target_relations.append(
                    {
                        "column": col,
                        "kind": "group_mean",
                        "score": None,
                        "groups": [
                            {"label": str(k), "value": round(float(v), 3)}
                            for k, v in grouped.items()
                        ],
                    }
                )
            if len(target_relations) >= 6:
                break

    return {
        "correlation": correlation,
        "target_column": req.target_column,
        "target_relations": target_relations,
    }


class ProposeFeaturesRequest(BaseModel):
    storage_key: str
    filename: str
    sheet_name: str | None = None
    target_column: str
    problem_type: ProblemType | None = None
    primary_metric: str | None = None
    recipe: Recipe | None = None
    cv_folds: int = 3
    max_features: int = 3


@app.post("/features/propose")
def propose_features(req: ProposeFeaturesRequest) -> dict[str, Any]:
    df = _load_stored_dataframe(req.storage_key, req.filename, req.sheet_name)
    if req.target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target '{req.target_column}' not in columns")
    try:
        result = propose_auto_features(
            df,
            target_column=req.target_column,
            problem_type=req.problem_type,
            primary_metric=req.primary_metric,
            recipe=req.recipe,
            cv_folds=max(2, min(5, req.cv_folds)),
            max_features=max(1, min(3, req.max_features)),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return result.to_dict()


class ImportUrlRequest(BaseModel):
    url: str
    table_index: int = 0
    storage_key: str


@app.post("/import-url")
def import_url_table(req: ImportUrlRequest) -> dict[str, Any]:
    try:
        extracted = extract_html_table_from_url(req.url, table_index=req.table_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not fetch URL table: {exc}") from exc

    store = store_from_env()
    try:
        store.put_bytes(req.storage_key, extracted.csv_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "filename": extracted.filename,
        "size_bytes": len(extracted.csv_bytes),
        "row_count": extracted.row_count,
        "column_count": extracted.column_count,
        "table_index": extracted.table_index,
        "tables_found": extracted.tables_found,
        "extractor": extracted.extractor,
    }
