"""Lightweight Auto Feature Engineering — narrow, CV-verified transforms.

Proposes up to 3 high-signal ``DeriveStep`` transforms (``date_parts``,
``log1p`` for skewed non-negative numerics, and ``ratio`` between numeric pairs)
and keeps each only when cross-validation holdout score improves.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from core.automl.engine import (
    ProblemType,
    _classification_metrics,
    _regression_metrics,
    infer_problem_type,
)
from core.recipe import Recipe, coerce_numeric_series, compile_recipe, prepare_training_frame
from core.recipe.schema import (
    ArithmeticExpr,
    ArithmeticOp,
    ColumnExpr,
    DatePart,
    DatePartExpr,
    DeriveStep,
    MathExpr,
    MathFn,
    StepSource,
)

logger = logging.getLogger(__name__)

__all__ = [
    "AutoFeatureResult",
    "FeatureEvaluation",
    "propose_auto_features",
]

_LOWER_IS_BETTER = {"mae", "rmse", "mape"}


@dataclass(frozen=True)
class FeatureEvaluation:
    step_id: str
    name: str
    kind: str
    before_score: float
    after_score: float
    delta: float
    kept: bool


@dataclass(frozen=True)
class AutoFeatureResult:
    problem_type: ProblemType
    metric: str
    baseline_score: float
    final_score: float
    steps: list[DeriveStep]
    evaluations: list[FeatureEvaluation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "problem_type": self.problem_type,
            "metric": self.metric,
            "baseline_score": round(self.baseline_score, 4),
            "final_score": round(self.final_score, 4),
            "steps": [s.model_dump(mode="json") for s in self.steps],
            "evaluations": [asdict(e) for e in self.evaluations],
        }


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return cleaned[:28] or "col"


def _make_step_id(prefix: str, used_ids: set[str]) -> str:
    base = re.sub(r"[^a-z0-9_-]+", "-", prefix.lower()).strip("-")[:54] or "auto-feat"
    candidate = base
    n = 2
    while candidate in used_ids:
        candidate = f"{base}-{n}"
        n += 1
    used_ids.add(candidate)
    return candidate


def _probe_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                make_column_selector(dtype_include="number"),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                make_column_selector(dtype_exclude="number"),
            ),
        ],
        remainder="drop",
    )


def _evaluate_recipe(
    X: pd.DataFrame,
    y: np.ndarray,
    *,
    recipe: Recipe,
    problem_type: ProblemType,
    metric: str,
    class_labels: list[str] | None,
    splitter: KFold | StratifiedKFold,
) -> float:
    estimator = (
        LogisticRegression(max_iter=400, class_weight="balanced", random_state=42)
        if problem_type == "classification"
        else Ridge(random_state=42)
    )
    steps: list[tuple[str, Any]] = []
    if recipe.transform_steps:
        steps.append(("recipe", compile_recipe(recipe, align=False)))
    steps.append(("prep", _probe_preprocessor()))
    steps.append(("model", estimator))
    pipe = Pipeline(steps)

    y_pred = cross_val_predict(pipe, X, y, cv=splitter, method="predict")
    if problem_type == "classification":
        y_proba = None
        if metric in {"roc_auc", "pr_auc"} and hasattr(estimator, "predict_proba"):
            try:
                y_proba = cross_val_predict(pipe, X, y, cv=splitter, method="predict_proba")
            except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
                y_proba = None
        metrics = _classification_metrics(y, y_pred, y_proba, class_labels or [])
    else:
        metrics = _regression_metrics(y, y_pred)
    val = metrics.get(metric)
    if val is None or not np.isfinite(float(val)):
        raise ValueError(f"Metric '{metric}' unavailable during CV evaluation")
    return float(val)


def _is_better(after: float, before: float, metric: str, min_delta: float = 1e-4) -> bool:
    if metric in _LOWER_IS_BETTER:
        return after < before - min_delta
    return after > before + min_delta


def _generate_candidates(
    X_cur: pd.DataFrame,
    existing_cols: set[str],
    used_ids: set[str],
) -> list[tuple[str, DeriveStep]]:
    candidates: list[tuple[str, DeriveStep]] = []

    # 1. Date parts (up to 1 datetime/date-like column -> month & is_weekend)
    for col in X_cur.columns:
        s = X_cur[col]
        is_dt = pd.api.types.is_datetime64_any_dtype(s)
        if not is_dt and (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            sample = s.dropna().astype("string").head(80)
            if len(sample) >= 5:
                parsed = pd.to_datetime(sample, errors="coerce")
                is_dt = float(parsed.notna().mean()) >= 0.8
        if not is_dt:
            continue
        for part, suffix in ((DatePart.MONTH, "month"), (DatePart.IS_WEEKEND, "is_weekend")):
            feat_name = f"{col}_{suffix}"
            if feat_name in existing_cols:
                continue
            step_id = _make_step_id(f"auto-date-{_slug(col)}-{suffix}", used_ids)
            candidates.append(
                (
                    "date_parts",
                    DeriveStep(
                        id=step_id,
                        source=StepSource.AUTO,
                        name=feat_name,
                        expr=DatePartExpr(column=str(col), part=part),
                        reason=f"Extract {suffix} from '{col}'.",
                    ),
                )
            )
        break

    # 2. log1p for positively skewed non-negative numeric columns
    num_cols = [
        str(c)
        for c in X_cur.select_dtypes(include="number").columns
        if not pd.api.types.is_bool_dtype(X_cur[c])
    ]
    skewed: list[tuple[float, str]] = []
    for col in num_cols:
        s = pd.to_numeric(X_cur[col], errors="coerce").dropna()
        if len(s) < 10 or s.nunique() <= 10 or float(s.min()) < 0:
            continue
        sk = float(s.skew())
        if np.isfinite(sk) and sk > 1.0:
            skewed.append((sk, col))
    skewed.sort(reverse=True)
    for _sk, col in skewed[:3]:
        feat_name = f"log1p_{col}"
        if feat_name in existing_cols:
            continue
        step_id = _make_step_id(f"auto-log1p-{_slug(col)}", used_ids)
        candidates.append(
            (
                "log1p",
                DeriveStep(
                    id=step_id,
                    source=StepSource.AUTO,
                    name=feat_name,
                    expr=MathExpr(fn=MathFn.LOG, operand=ColumnExpr(name=col)),
                    reason=f"Apply log1p to skewed numeric column '{col}'.",
                ),
            )
        )

    # 3. Safe ratios between top non-zero numeric pairs
    nonzero_cols = []
    for col in num_cols:
        s = pd.to_numeric(X_cur[col], errors="coerce").dropna()
        if len(s) < 10 or s.nunique() <= 5:
            continue
        nz_share = float((s != 0).mean())
        if nz_share >= 0.8:
            nonzero_cols.append(col)
    pair_count = 0
    for i, a in enumerate(nonzero_cols[:4]):
        for b in nonzero_cols[i + 1 : 4]:
            if pair_count >= 3:
                break
            for left, right in ((a, b), (b, a)):
                feat_name = f"{left}_per_{right}"
                if feat_name in existing_cols:
                    continue
                step_id = _make_step_id(f"auto-ratio-{_slug(left)}-{_slug(right)}", used_ids)
                candidates.append(
                    (
                        "ratio",
                        DeriveStep(
                            id=step_id,
                            source=StepSource.AUTO,
                            name=feat_name,
                            expr=ArithmeticExpr(
                                op=ArithmeticOp.DIVIDE,
                                left=ColumnExpr(name=left),
                                right=ColumnExpr(name=right),
                            ),
                            reason=f"Ratio '{left}' divided by '{right}'.",
                        ),
                    )
                )
                pair_count += 1
                break
        if pair_count >= 3:
            break

    return candidates


def propose_auto_features(
    df: pd.DataFrame,
    *,
    target_column: str,
    problem_type: ProblemType | None = None,
    primary_metric: str | None = None,
    recipe: Recipe | None = None,
    cv_folds: int = 3,
    max_features: int = 3,
    max_sample_rows: int = 2500,
    random_state: int = 42,
) -> AutoFeatureResult:
    """Propose up to ``max_features`` safe DeriveSteps verified by CV holdout improvement."""
    base_recipe = recipe or Recipe()
    X, y_raw = prepare_training_frame(df, base_recipe, target_column)

    resolved_problem = problem_type or infer_problem_type(y_raw).problem_type
    if resolved_problem == "regression" and not pd.api.types.is_numeric_dtype(y_raw):
        y_raw, _, _ = coerce_numeric_series(y_raw)
        y_raw = pd.to_numeric(y_raw, errors="coerce")

    has_target = y_raw.notna().to_numpy()
    X = X.loc[has_target].reset_index(drop=True)
    y_raw = y_raw.loc[has_target].reset_index(drop=True)
    if len(X) < 10:
        raise ValueError("Need at least 10 non-empty rows to evaluate auto-engineered features")

    if len(X) > max_sample_rows:
        if resolved_problem == "classification":
            y_str = y_raw.astype(str)
            counts = y_str.value_counts()
            if len(counts) > 1 and int(counts.min()) >= 2:
                splitter_sub = StratifiedShuffleSplit(
                    n_splits=1, train_size=max_sample_rows, random_state=random_state
                )
                keep_idx, _ = next(splitter_sub.split(X, y_str))
                X = X.iloc[keep_idx].reset_index(drop=True)
                y_raw = y_raw.iloc[keep_idx].reset_index(drop=True)
            else:
                X = X.sample(n=max_sample_rows, random_state=random_state)
                y_raw = y_raw.loc[X.index].reset_index(drop=True)
                X = X.reset_index(drop=True)
        else:
            X = X.sample(n=max_sample_rows, random_state=random_state)
            y_raw = y_raw.loc[X.index].reset_index(drop=True)
            X = X.reset_index(drop=True)

    class_labels: list[str] | None = None
    if resolved_problem == "classification":
        enc = LabelEncoder()
        y = enc.fit_transform(y_raw.astype(str))
        class_labels = [str(c) for c in enc.classes_]
        metric = primary_metric or "f1_macro"
        min_count = int(np.bincount(y).min())
        n_splits = max(2, min(cv_folds, min_count))
        splitter: KFold | StratifiedKFold = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        metric = primary_metric or "r2"
        n_splits = max(2, min(cv_folds, len(X)))
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    baseline_score = _evaluate_recipe(
        X,
        y,
        recipe=base_recipe,
        problem_type=resolved_problem,
        metric=metric,
        class_labels=class_labels,
        splitter=splitter,
    )

    if base_recipe.transform_steps:
        X_cur = compile_recipe(base_recipe, align=False).fit_transform(X, y)
    else:
        X_cur = X

    used_ids = {s.id for s in base_recipe.steps}
    existing_cols = {str(c) for c in X_cur.columns} | {target_column}
    candidates = _generate_candidates(X_cur, existing_cols, used_ids)

    kept_steps: list[DeriveStep] = []
    evaluations: list[FeatureEvaluation] = []
    current_score = baseline_score

    for kind, step in candidates:
        if len(kept_steps) >= max_features:
            break
        trial_recipe = Recipe(
            schema_version=base_recipe.schema_version,
            steps=[*base_recipe.steps, *kept_steps, step],
        )
        try:
            score = _evaluate_recipe(
                X,
                y,
                recipe=trial_recipe,
                problem_type=resolved_problem,
                metric=metric,
                class_labels=class_labels,
                splitter=splitter,
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            logger.debug("Skipping candidate feature %s: %s", step.name, exc)
            continue

        improved = _is_better(score, current_score, metric)
        delta = score - current_score
        evaluations.append(
            FeatureEvaluation(
                step_id=step.id,
                name=step.name,
                kind=kind,
                before_score=round(current_score, 4),
                after_score=round(score, 4),
                delta=round(delta, 4),
                kept=improved,
            )
        )
        if improved:
            signed = f"{delta:+.4f}"
            enriched = step.model_copy(
                update={
                    "reason": (
                        f"{step.reason} Improved {n_splits}-fold CV {metric} "
                        f"from {current_score:.4f} to {score:.4f} ({signed})."
                    )
                }
            )
            kept_steps.append(enriched)
            current_score = score

    return AutoFeatureResult(
        problem_type=resolved_problem,
        metric=metric,
        baseline_score=baseline_score,
        final_score=current_score,
        steps=kept_steps,
        evaluations=evaluations,
    )
