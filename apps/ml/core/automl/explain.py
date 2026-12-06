"""Model explainability — permutation importance in input feature space."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from core.automl.registry import default_n_jobs


class FeatureImportance(BaseModel):
    feature: str
    importance: float
    std: float


def explain_model(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    problem_type: str = "classification",
    max_samples: int = 200,
    n_repeats: int = 5,
    random_state: int = 42,
    n_jobs: int | None = None,
) -> list[FeatureImportance]:
    """Compute model-agnostic permutation importance on raw input columns."""
    if len(X) == 0:
        return []

    if len(X) > max_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), size=max_samples, replace=False)
        X_eval = X.iloc[idx]
        y_eval = y.iloc[idx] if isinstance(y, pd.Series) else np.asarray(y)[idx]
    else:
        X_eval = X
        y_eval = y

    scoring = "f1_macro" if problem_type == "classification" else "r2"
    result = permutation_importance(
        pipeline,
        X_eval,
        y_eval,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=default_n_jobs() if n_jobs is None else n_jobs,
    )

    items = [
        FeatureImportance(
            feature=str(col),
            importance=round(float(imp), 5),
            std=round(float(std), 5),
        )
        for col, imp, std in zip(
            X_eval.columns, result.importances_mean, result.importances_std
        )
    ]
    items.sort(key=lambda item: item.importance, reverse=True)
    return items
