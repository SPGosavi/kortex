"""Target-leakage and identifier detection."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.automl.engine import infer_problem_type

logger = logging.getLogger(__name__)

LeakageSeverity = Literal["high", "medium", "low"]
LeakageKind = Literal["identifier", "perfect_predictor", "target_duplicate", "constant"]


class LeakageWarning(BaseModel):
    column: str
    kind: LeakageKind
    severity: LeakageSeverity
    score: float | None = None
    message: str
    recommended_action: str = "drop_columns"


def detect_leakage(
    df: pd.DataFrame,
    target_column: str | None = None,
    *,
    perfect_threshold: float = 0.96,
) -> list[LeakageWarning]:
    """Scan ``df`` for IDs, constant columns, and suspiciously predictive features."""
    warnings: list[LeakageWarning] = []
    n_rows = len(df)
    if n_rows == 0:
        return warnings

    y_raw = df[target_column] if target_column and target_column in df.columns else None
    is_clf = False
    y_encoded: np.ndarray | None = None
    if y_raw is not None:
        is_clf = infer_problem_type(y_raw).problem_type == "classification"
        if is_clf:
            y_encoded = LabelEncoder().fit_transform(y_raw.astype(str))
        else:
            y_encoded = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)

    for col in df.columns:
        if col == target_column:
            continue
        s = df[col]
        n_valid = int(s.notna().sum())
        n_unique = int(s.nunique(dropna=True))

        if n_unique <= 1:
            warnings.append(
                LeakageWarning(
                    column=str(col),
                    kind="constant",
                    severity="low",
                    message=f"'{col}' has only {n_unique} unique value(s) and carries no signal.",
                )
            )
            continue

        unique_ratio = n_unique / max(1, n_valid)
        if n_rows >= 20 and unique_ratio >= 0.98 and not pd.api.types.is_float_dtype(s):
            warnings.append(
                LeakageWarning(
                    column=str(col),
                    kind="identifier",
                    severity="medium",
                    score=round(unique_ratio, 3),
                    message=f"'{col}' is {unique_ratio:.0%} unique. It's likely an ID column, which lets a model memorise rows.",
                )
            )
            continue

        if y_raw is None or y_encoded is None or n_rows < 20:
            continue

        # Exact/string match with target
        if s.astype("string").equals(y_raw.astype("string")):
            warnings.append(
                LeakageWarning(
                    column=str(col),
                    kind="target_duplicate",
                    severity="high",
                    score=1.0,
                    message=f"'{col}' is identical to target '{target_column}'.",
                )
            )
            continue

        # Fast 1-feature decision stump CV check
        try:
            if pd.api.types.is_numeric_dtype(s):
                X_col = pd.to_numeric(s, errors="coerce").fillna(-999999.0).to_numpy().reshape(-1, 1)
            else:
                codes = LabelEncoder().fit_transform(s.astype("string").fillna("__NA__"))
                X_col = codes.reshape(-1, 1)

            if is_clf:
                min_cnt = int(np.bincount(y_encoded).min())
                if min_cnt < 2:
                    continue
                splitter = StratifiedKFold(n_splits=min(3, min_cnt), shuffle=True, random_state=42)
                est = DecisionTreeClassifier(max_depth=2, random_state=42)
                scoring = "f1_macro"
            else:
                valid_mask = np.isfinite(y_encoded)
                if valid_mask.sum() < 20:
                    continue
                X_col = X_col[valid_mask]
                y_fit = y_encoded[valid_mask]
                splitter = KFold(n_splits=3, shuffle=True, random_state=42)
                est = DecisionTreeRegressor(max_depth=2, random_state=42)
                scoring = "r2"
                score = float(np.mean(cross_val_score(est, X_col, y_fit, cv=splitter, scoring=scoring)))
                if score >= perfect_threshold:
                    warnings.append(
                        LeakageWarning(
                            column=str(col),
                            kind="perfect_predictor",
                            severity="high",
                            score=round(score, 3),
                            message=f"Single feature '{col}' predicts '{target_column}' with R²={score:.3f} on its own. Check it isn't only known after the outcome.",
                        )
                    )
                continue

            score = float(np.mean(cross_val_score(est, X_col, y_encoded, cv=splitter, scoring=scoring)))
            if score >= perfect_threshold:
                warnings.append(
                    LeakageWarning(
                        column=str(col),
                        kind="perfect_predictor",
                        severity="high",
                        score=round(score, 3),
                        message=f"Single feature '{col}' predicts '{target_column}' with F1={score:.3f} on its own. Check it isn't only known after the outcome.",
                    )
                )
        except (ValueError, TypeError, KeyError, RuntimeError) as exc:
            logger.debug("Skipping leakage check for column %s: %s", col, exc)
            continue

    return warnings
