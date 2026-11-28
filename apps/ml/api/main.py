"""Thin FastAPI layer over Kortex core/."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from core.automl import AutoMLEngine, ProblemType
from core.automl.explain import FeatureImportance, explain_model
from core.codegen import generate_export_bundle
from core.ingestion import load_csv_bytes, load_excel_bytes
from core.leakage import LeakageWarning, detect_leakage
from core.profiling import DatasetProfile, profile_dataframe
from core.recipe import Recipe, ValidationIssue, prepare_training_frame
from core.recipe.ops import apply_reshape_steps, fit_step, transform_step

app = FastAPI(title="Kortex ML Service", version="0.1.0")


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
    file: UploadFile = File(...),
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
        if req.recipe is not None:
            X, y = prepare_training_frame(df, req.recipe, req.target_column)
        else:
            X = df.drop(columns=[req.target_column])
            y = df[req.target_column]
        if engine.target_encoder is not None:
            y = engine.target_encoder.transform(y.astype(str))
        importances = explain_model(
            engine.trained_models[result.recommended_model],
            X,
            y,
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
