"""Kortex AutoML engine v2 — cross-validated, recipe-aware, callback-driven.

Ports and upgrades ``DynamicML/automl_engine.py``:
- Actual KFold / StratifiedKFold cross-validation (never a single 80/20 holdout).
- Recipe-compiled preprocessing inside the Pipeline so stateful transforms refit
  per fold, preventing leakage.
- Full metric suite (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion
  matrix / MAE, RMSE, R², MAPE, residual summary).
- Confidence-scored problem-type inference and ranked target column suggestions.
- Per-model progress callback and time budget for live SSE leaderboards.
- Human-in-the-loop: trains and ranks all candidates, marks ``recommended_model``,
  and keeps every fitted pipeline available for explicit user selection.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from core.automl.registry import ProblemType, get_models, is_slim_mode
from core.recipe import Recipe, coerce_numeric_series, compile_recipe, prepare_training_frame

__all__ = [
    "AutoMLEngine",
    "ModelResult",
    "ProblemInference",
    "ProblemType",
    "TargetSuggestion",
    "TrainingResult",
    "infer_problem_type",
    "suggest_target_columns",
]

_TARGET_NAME_HINTS = (
    "target",
    "label",
    "class",
    "outcome",
    "churn",
    "fraud",
    "default",
    "survived",
    "species",
    "diagnosis",
    "price",
    "salary",
    "revenue",
    "sales",
    "score",
    "amount",
    "status",
    "y",
)


@dataclass(frozen=True)
class ProblemInference:
    problem_type: ProblemType
    confidence: float
    reason: str


@dataclass(frozen=True)
class TargetSuggestion:
    column: str
    problem_type: ProblemType
    confidence: float
    reason: str


@dataclass
class ModelResult:
    name: str
    primary_metric: str
    primary_score: float
    cv_scores: list[float]
    metrics: dict[str, Any]
    train_seconds: float
    status: str = "done"
    error: str | None = None
    pipeline: Pipeline | None = field(default=None, repr=False)


@dataclass
class TrainingResult:
    problem_type: ProblemType
    target_column: str
    primary_metric: str
    recommended_model: str
    candidates: list[ModelResult]
    feature_names: list[str]
    class_labels: list[str] | None = None

    @property
    def leaderboard(self) -> list[dict[str, Any]]:
        return [
            {
                "name": c.name,
                "primary_metric": c.primary_metric,
                "primary_score": c.primary_score,
                "cv_scores": c.cv_scores,
                "metrics": c.metrics,
                "train_seconds": c.train_seconds,
                "status": c.status,
                "error": c.error,
                "is_recommended": c.name == self.recommended_model,
            }
            for c in self.candidates
        ]


def infer_problem_type(y: pd.Series) -> ProblemInference:
    """Infer classification vs regression with a confidence score and reason."""
    clean = y.dropna()
    n = len(clean)
    if n == 0:
        return ProblemInference("classification", 0.5, "Target has no non-null values; defaulting to classification.")

    if isinstance(clean.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(clean):
        return ProblemInference("classification", 0.99, f"Categorical/boolean dtype with {clean.nunique()} classes.")

    if pd.api.types.is_object_dtype(clean) or pd.api.types.is_string_dtype(clean):
        n_unique = int(clean.nunique())
        if n_unique <= max(20, int(0.1 * n)):
            return ProblemInference("classification", 0.95, f"String/object target with {n_unique} distinct classes.")
        return ProblemInference("classification", 0.65, f"High-cardinality string target ({n_unique} unique values).")

    if pd.api.types.is_float_dtype(clean):
        # Integer-valued floats with very few unique values (e.g. 0.0 / 1.0) are often binary targets.
        is_whole = bool(np.all(np.isclose(clean.to_numpy(dtype=float) % 1.0, 0.0)))
        n_unique = int(clean.nunique())
        if is_whole and n_unique <= 10:
            return ProblemInference("classification", 0.75, f"Whole-number float with {n_unique} unique values.")
        return ProblemInference("regression", 0.95, f"Continuous float target with {n_unique} unique values.")

    if pd.api.types.is_integer_dtype(clean):
        n_unique = int(clean.nunique())
        ratio = n_unique / max(1, n)
        if n_unique <= 2:
            return ProblemInference("classification", 0.98, "Binary integer target (2 unique values).")
        if n_unique <= 15 and ratio < 0.2:
            return ProblemInference(
                "classification",
                0.85,
                f"Low-cardinality integer ({n_unique} unique values across {n} rows).",
            )
        return ProblemInference(
            "regression",
            0.85 if n_unique > 30 else 0.65,
            f"Integer target with {n_unique} unique values ({ratio:.0%} cardinality).",
        )

    return ProblemInference("classification", 0.5, "Fallback to classification.")


def suggest_target_columns(df: pd.DataFrame, top_k: int = 5) -> list[TargetSuggestion]:
    """Rank columns by likelihood of being the prediction target."""
    n = len(df)
    suggestions: list[TargetSuggestion] = []
    cols = list(df.columns)

    for idx, col in enumerate(cols):
        s = df[col]
        null_frac = float(s.isna().mean()) if n else 1.0
        if null_frac > 0.5:
            continue
        n_unique = int(s.nunique(dropna=True))
        if n_unique <= 1:
            continue
        # Skip likely row IDs (unique strings/sequential ints).
        if n > 20 and n_unique == n and (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue

        score = 0.2
        reasons: list[str] = []
        lower = str(col).lower()

        if any(h == lower or lower.endswith(f"_{h}") or lower.startswith(f"{h}_") for h in _TARGET_NAME_HINTS):
            score += 0.45
            reasons.append("name matches common target convention")
        if idx == len(cols) - 1:
            score += 0.15
            reasons.append("final column in table")

        inf = infer_problem_type(s)
        if inf.problem_type == "classification" and 2 <= n_unique <= 12:
            score += 0.2
            reasons.append(f"clean {n_unique}-class target")
        elif inf.problem_type == "regression" and n_unique > 15:
            score += 0.15
            reasons.append("continuous numeric target")

        if null_frac == 0.0:
            score += 0.05
            reasons.append("no missing values")

        suggestions.append(
            TargetSuggestion(
                column=str(col),
                problem_type=inf.problem_type,
                confidence=round(min(0.99, score), 2),
                reason="; ".join(reasons) or inf.reason,
            )
        )

    suggestions.sort(key=lambda item: item.confidence, reverse=True)
    return suggestions[:top_k]


def _default_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    labels: list[str],
) -> dict[str, Any]:
    is_binary = len(labels) == 2
    avg = "binary" if is_binary else "macro"

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "labels": labels,
    }

    if y_proba is not None:
        try:
            if is_binary:
                pos_proba = y_proba[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_true, pos_proba))
                metrics["pr_auc"] = float(average_precision_score(y_true, pos_proba))
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
                )
        except ValueError:
            pass
    return metrics


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    residuals = y_true - y_pred
    nonzero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])))
        if np.any(nonzero)
        else None
    )
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": rmse,
        "r2": float(r2_score(y_true, y_pred)),
        "mape": mape,
        "residuals": {
            "mean": float(np.mean(residuals)),
            "std": float(np.std(residuals)),
            "min": float(np.min(residuals)),
            "max": float(np.max(residuals)),
        },
    }


def _positive_int_env(name: str, slim_default: int) -> int | None:
    raw = os.getenv(name)
    if raw is not None and raw.strip():
        val = raw.strip().lower()
        if val in {"0", "none", "false", "off"}:
            return None
        try:
            parsed = int(val)
            return parsed if parsed > 0 else None
        except ValueError:
            pass
    return slim_default if is_slim_mode() else None


class AutoMLEngine:
    """Cross-validated AutoML engine with recipe compilation and progress callbacks."""

    def __init__(
        self,
        target_column: str,
        *,
        problem_type: ProblemType | None = None,
        primary_metric: str | None = None,
        recipe: Recipe | None = None,
        cv_folds: int = 5,
        time_budget_sec: float | None = None,
        random_state: int = 42,
        on_model_complete: Callable[[ModelResult], None] | None = None,
        max_train_rows: int | None = None,
        max_cv_folds: int | None = None,
    ) -> None:
        self.target_column = target_column
        self.problem_type = problem_type
        self.primary_metric = primary_metric
        self.recipe = recipe
        self.cv_folds = cv_folds
        self.time_budget_sec = time_budget_sec
        self.random_state = random_state
        self.on_model_complete = on_model_complete
        self.max_train_rows = (
            _positive_int_env("MAX_TRAIN_ROWS", 15000) if max_train_rows is None else max_train_rows
        )
        self.max_cv_folds = (
            _positive_int_env("MAX_CV_FOLDS", 3) if max_cv_folds is None else max_cv_folds
        )

        self.target_encoder: LabelEncoder | None = None
        self.class_labels: list[str] | None = None
        self.feature_names: list[str] = []
        self.trained_models: dict[str, Pipeline] = {}
        self.last_result: TrainingResult | None = None
        self.dropped_target_rows = 0
        # The exact (X, encoded y) the models were fit on, for explainability.
        self.train_X: pd.DataFrame | None = None
        self.train_y: np.ndarray | None = None

    def _build_preprocessor(self, X: pd.DataFrame) -> Any:
        if self.recipe is not None:
            return Pipeline(
                [
                    ("recipe", compile_recipe(self.recipe)),
                    ("impute", SimpleImputer(strategy="median")),
                ]
            )
        return _default_preprocessor(X)

    def train(self, df: pd.DataFrame) -> TrainingResult:
        if self.recipe is not None:
            X, y_raw = prepare_training_frame(df, self.recipe, self.target_column)
        else:
            if self.target_column not in df.columns:
                raise KeyError(f"target column '{self.target_column}' not found in DataFrame")
            y_raw = df[self.target_column]
            X = df.drop(columns=[self.target_column])

        if len(X) == 0:
            raise ValueError("dataset has 0 rows after preprocessing")

        if self.problem_type is None:
            self.problem_type = infer_problem_type(y_raw).problem_type

        if self.problem_type == "regression" and not pd.api.types.is_numeric_dtype(y_raw):
            # "$1,200"-style targets: same adaptive coercion the recipe uses for features.
            y_raw, _, _ = coerce_numeric_series(y_raw)
            y_raw = pd.to_numeric(y_raw, errors="coerce")

        # Rows without a target can't be learned from; models would fail on NaN
        # (regression) or learn a bogus "nan" class (classification).
        has_target = y_raw.notna().to_numpy()
        self.dropped_target_rows = int((~has_target).sum())
        if self.dropped_target_rows:
            X = X.loc[has_target].reset_index(drop=True)
            y_raw = y_raw.loc[has_target].reset_index(drop=True)
        if len(X) < 2:
            raise ValueError(f"target column '{self.target_column}' has fewer than 2 non-empty values")

        if self.max_train_rows is not None and self.max_train_rows > 0 and len(X) > self.max_train_rows:
            if self.problem_type == "classification":
                y_str = y_raw.astype(str)
                counts = y_str.value_counts()
                if len(counts) > 1 and int(counts.min()) >= 2 and self.max_train_rows >= len(counts):
                    splitter_sub = StratifiedShuffleSplit(
                        n_splits=1, train_size=self.max_train_rows, random_state=self.random_state
                    )
                    keep_idx, _ = next(splitter_sub.split(X, y_str))
                    X = X.iloc[keep_idx].reset_index(drop=True)
                    y_raw = y_raw.iloc[keep_idx].reset_index(drop=True)
                else:
                    X = X.sample(n=self.max_train_rows, random_state=self.random_state)
                    y_raw = y_raw.loc[X.index].reset_index(drop=True)
                    X = X.reset_index(drop=True)
            else:
                X = X.sample(n=self.max_train_rows, random_state=self.random_state)
                y_raw = y_raw.loc[X.index].reset_index(drop=True)
                X = X.reset_index(drop=True)

        self.feature_names = list(X.columns)
        effective_cv_folds = (
            min(self.cv_folds, self.max_cv_folds)
            if self.max_cv_folds is not None and self.max_cv_folds >= 2
            else self.cv_folds
        )

        if self.problem_type == "classification":
            self.target_encoder = LabelEncoder()
            y = self.target_encoder.fit_transform(y_raw.astype(str))
            self.class_labels = [str(c) for c in self.target_encoder.classes_]
            primary_metric = self.primary_metric or "f1_macro"
            min_class_count = int(np.bincount(y).min())
            n_splits = max(2, min(effective_cv_folds, min_class_count))
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        else:
            self.target_encoder = None
            self.class_labels = None
            y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
            primary_metric = self.primary_metric or "r2"
            n_splits = max(2, min(effective_cv_folds, len(X)))
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        models = get_models(self.problem_type, random_state=self.random_state)
        candidates: list[ModelResult] = []
        self.trained_models = {}
        self.train_X, self.train_y = X, y
        run_start = time.monotonic()

        for name, estimator in models.items():
            if (
                self.time_budget_sec is not None
                and candidates
                and (time.monotonic() - run_start) >= self.time_budget_sec
            ):
                break

            t0 = time.monotonic()
            pipe = Pipeline(
                [
                    ("preprocessor", self._build_preprocessor(X)),
                    ("model", clone(estimator)),
                ]
            )
            try:
                y_pred = cross_val_predict(pipe, X, y, cv=splitter, method="predict")
                y_proba = None
                if self.problem_type == "classification" and hasattr(estimator, "predict_proba"):
                    try:
                        y_proba = cross_val_predict(
                            pipe, X, y, cv=splitter, method="predict_proba"
                        )
                    except (
                        AttributeError,
                        NotImplementedError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ):
                        y_proba = None

                # Compute per-fold primary score and full out-of-fold metrics.
                fold_scores: list[float] = []
                for _train_idx, val_idx in splitter.split(X, y):
                    if self.problem_type == "classification":
                        fold_m = _classification_metrics(
                            y[val_idx],
                            y_pred[val_idx],
                            y_proba[val_idx] if y_proba is not None else None,
                            self.class_labels or [],
                        )
                    else:
                        fold_m = _regression_metrics(y[val_idx], y_pred[val_idx])
                    fold_scores.append(float(fold_m.get(primary_metric, 0.0)))

                if self.problem_type == "classification":
                    metrics = _classification_metrics(
                        y, y_pred, y_proba, self.class_labels or []
                    )
                else:
                    metrics = _regression_metrics(y, y_pred)

                primary_score = float(metrics[primary_metric])

                # Fit final pipeline on all training data for inference / export.
                pipe.fit(X, y)
                self.trained_models[name] = pipe

                res = ModelResult(
                    name=name,
                    primary_metric=primary_metric,
                    primary_score=primary_score,
                    cv_scores=fold_scores,
                    metrics=metrics,
                    train_seconds=round(time.monotonic() - t0, 3),
                    status="done",
                    pipeline=pipe,
                )
            except Exception as exc:  # noqa: BLE001
                res = ModelResult(
                    name=name,
                    primary_metric=primary_metric,
                    primary_score=-np.inf,
                    cv_scores=[],
                    metrics={},
                    train_seconds=round(time.monotonic() - t0, 3),
                    status="failed",
                    error=str(exc),
                )

            candidates.append(res)
            if self.on_model_complete is not None:
                self.on_model_complete(res)

        lower_is_better = primary_metric in ("mae", "rmse", "mape")
        done_candidates = [c for c in candidates if c.status == "done"]
        done_candidates.sort(
            key=lambda c: c.primary_score,
            reverse=not lower_is_better,
        )
        failed_candidates = [c for c in candidates if c.status != "done"]
        ordered = done_candidates + failed_candidates

        recommended = done_candidates[0].name if done_candidates else ""
        result = TrainingResult(
            problem_type=self.problem_type,
            target_column=self.target_column,
            primary_metric=primary_metric,
            recommended_model=recommended,
            candidates=ordered,
            feature_names=self.feature_names,
            class_labels=self.class_labels,
        )
        self.last_result = result
        return result

    def predict(self, df: pd.DataFrame, model_name: str | None = None) -> np.ndarray:
        """Score rows using a user-selected model (or the recommended model)."""
        if not self.trained_models:
            raise RuntimeError("no trained models available; call train() first")
        name = model_name or (self.last_result.recommended_model if self.last_result else "")
        if name not in self.trained_models:
            raise KeyError(f"model '{name}' not found; available: {sorted(self.trained_models)}")
        preds = self.trained_models[name].predict(df[self.feature_names])
        if self.target_encoder is not None:
            return self.target_encoder.inverse_transform(preds)
        return preds
