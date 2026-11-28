"""Model zoo for Kortex AutoML."""

from __future__ import annotations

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


def get_models(
    problem_type: ProblemType,
    *,
    random_state: int = 42,
    balanced: bool = True,
) -> dict[str, Any]:
    """Return candidate estimators for the given problem type.

    Includes LightGBM and XGBoost when installed, falling back gracefully
    if either optional package is unavailable.
    """
    class_weight = "balanced" if balanced else None

    if problem_type == "classification":
        models: dict[str, Any] = {
            "RandomForest": RandomForestClassifier(
                n_estimators=100, class_weight=class_weight, random_state=random_state, n_jobs=-1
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
        try:
            from lightgbm import LGBMClassifier

            models["LightGBM"] = LGBMClassifier(
                n_estimators=100,
                class_weight=class_weight,
                random_state=random_state,
                verbose=-1,
                n_jobs=-1,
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
                n_jobs=-1,
            )
        except ImportError:
            pass
        return models

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=100, random_state=random_state, n_jobs=-1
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
    try:
        from lightgbm import LGBMRegressor

        models["LightGBM"] = LGBMRegressor(
            n_estimators=100, random_state=random_state, verbose=-1, n_jobs=-1
        )
    except ImportError:
        pass
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=100, random_state=random_state, verbosity=0, n_jobs=-1
        )
    except ImportError:
        pass
    return models
