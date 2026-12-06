"""Model zoo for Kortex AutoML."""

from __future__ import annotations

import os
from typing import Any, Literal

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

ProblemType = Literal["classification", "regression"]


def _is_truthy(val: str | None) -> bool:
    return bool(val and val.strip().lower() in {"1", "true", "yes"})


def is_slim_mode() -> bool:
    """Return True when KORTEX_SLIM=true (512 MB / free-tier mode)."""
    return _is_truthy(os.getenv("KORTEX_SLIM"))


def default_n_jobs() -> int:
    """Resolve sklearn/booster parallelism (`ML_N_JOBS`, or 1 in slim mode)."""
    raw = os.getenv("ML_N_JOBS")
    if raw is not None and raw.strip():
        try:
            return int(raw.strip())
        except ValueError:
            pass
    return 1 if is_slim_mode() else -1


def boosters_disabled() -> bool:
    return is_slim_mode() or _is_truthy(os.getenv("KORTEX_DISABLE_BOOSTERS"))


def get_models(
    problem_type: ProblemType,
    *,
    random_state: int = 42,
    balanced: bool = True,
    n_jobs: int | None = None,
) -> dict[str, Any]:
    """Return candidate estimators for the given problem type.

    Includes LightGBM and XGBoost when installed and not disabled, falling back
    gracefully if either optional package is unavailable.
    """
    class_weight = "balanced" if balanced else None
    jobs = default_n_jobs() if n_jobs is None else n_jobs
    skip_boosters = boosters_disabled()

    if problem_type == "classification":
        models: dict[str, Any] = {
            "RandomForest": RandomForestClassifier(
                n_estimators=100, class_weight=class_weight, random_state=random_state, n_jobs=jobs
            ),
            "GradientBoosting": GradientBoostingClassifier(
                n_estimators=100, random_state=random_state
            ),
            "LogisticRegression": LogisticRegression(
                max_iter=1000, class_weight=class_weight, random_state=random_state
            ),
            "SVM": SVC(probability=True, class_weight=class_weight, random_state=random_state),
            "KNN": KNeighborsClassifier(),
        }
        if not skip_boosters:
            try:
                from lightgbm import LGBMClassifier

                models["LightGBM"] = LGBMClassifier(
                    n_estimators=100,
                    class_weight=class_weight,
                    random_state=random_state,
                    verbose=-1,
                    n_jobs=jobs,
                )
            except ImportError:
                pass
            try:
                from xgboost import XGBClassifier

                models["XGBoost"] = XGBClassifier(
                    n_estimators=100,
                    random_state=random_state,
                    eval_metric="logloss",
                    verbosity=0,
                    n_jobs=jobs,
                )
            except ImportError:
                pass
        return models

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=random_state, n_jobs=jobs
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=100, random_state=random_state
        ),
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(random_state=random_state),
        "Lasso": Lasso(random_state=random_state),
        "SVR": SVR(),
        "KNN": KNeighborsRegressor(),
    }
    if not skip_boosters:
        try:
            from lightgbm import LGBMRegressor

            models["LightGBM"] = LGBMRegressor(
                n_estimators=100, random_state=random_state, verbose=-1, n_jobs=jobs
            )
        except ImportError:
            pass
        try:
            from xgboost import XGBRegressor

            models["XGBoost"] = XGBRegressor(
                n_estimators=100, random_state=random_state, verbosity=0, n_jobs=jobs
            )
        except ImportError:
            pass
    return models
