"""Tests for core.automl — CV training, callbacks, problem inference, and target suggestions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.automl import AutoMLEngine, infer_problem_type, suggest_target_columns
from core.recipe import Recipe


def test_infer_problem_type():
    clf_str = infer_problem_type(pd.Series(["cat", "dog", "cat", "bird"]))
    assert clf_str.problem_type == "classification"
    assert clf_str.confidence >= 0.9

    clf_bin = infer_problem_type(pd.Series([0, 1, 0, 1, 1, 0] * 10))
    assert clf_bin.problem_type == "classification"

    reg_float = infer_problem_type(pd.Series(np.linspace(10.5, 99.9, 100)))
    assert reg_float.problem_type == "regression"
    assert reg_float.confidence >= 0.9


def test_suggest_target_columns_ranks_churn_over_id():
    n = 50
    df = pd.DataFrame(
        {
            "customer_id": [f"ID_{i}" for i in range(n)],
            "age": np.linspace(20, 65, n),
            "churn": ["yes" if i % 3 == 0 else "no" for i in range(n)],
        }
    )
    suggestions = suggest_target_columns(df)
    assert suggestions[0].column == "churn"
    assert all(s.column != "customer_id" for s in suggestions)


def test_iris_automl_with_recipe_and_callback():
    path = Path(__file__).resolve().parents[3] / "dataset" / "Iris.csv"
    if not path.exists():
        pytest.skip("Iris.csv not found")

    df = pd.read_csv(path)
    recipe = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "drop-id",
                    "op": "drop_columns",
                    "columns": ["Id"],
                    "source": "auto",
                    "reason": "Row index",
                },
                {
                    "id": "impute",
                    "op": "impute",
                    "columns": ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
                    "strategy": "median",
                },
            ]
        }
    )

    seen_callbacks = []
    engine = AutoMLEngine(
        target_column="Species",
        recipe=recipe,
        cv_folds=4,
        on_model_complete=lambda res: seen_callbacks.append(res.name),
    )
    result = engine.train(df)

    assert result.problem_type == "classification"
    assert result.primary_metric == "f1_macro"
    assert len(seen_callbacks) == len(result.candidates)
    assert "LightGBM" in result.trained_models if hasattr(result, "trained_models") else "LightGBM" in engine.trained_models
    assert "XGBoost" in engine.trained_models

    top = result.candidates[0]
    assert top.status == "done"
    assert top.primary_score > 0.85
    assert len(top.cv_scores) == 4
    assert "confusion_matrix" in top.metrics
    assert "roc_auc" in top.metrics

    # Human-in-the-loop: can predict with any candidate, not just the top one.
    preds = engine.predict(df.iloc[:5], model_name="RandomForest")
    assert len(preds) == 5
    assert set(preds).issubset({"Iris-setosa", "Iris-versicolor", "Iris-virginica"})


def test_regression_and_time_budget():
    rng = np.random.default_rng(7)
    n = 120
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(5, 2, n)
    y = 3.0 * x1 - 1.5 * x2 + rng.normal(0, 0.2, n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "price": y})

    engine = AutoMLEngine(target_column="price", cv_folds=3, time_budget_sec=0.001)
    result = engine.train(df)

    assert result.problem_type == "regression"
    assert result.primary_metric == "r2"
    # Time budget of 1ms should stop after the first model finishes.
    assert len(result.candidates) == 1
    assert "rmse" in result.candidates[0].metrics
    assert "mae" in result.candidates[0].metrics
    assert "residuals" in result.candidates[0].metrics


def test_rows_with_missing_target_are_dropped():
    """Regression for laptop_prices.csv: 2 empty prices made every model fail."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=40)
    y = 3 * x + rng.normal(scale=0.1, size=40)
    y[[3, 17]] = np.nan
    df = pd.DataFrame({"x": x, "y": y})

    engine = AutoMLEngine(target_column="y", problem_type="regression", cv_folds=3)
    result = engine.train(df)

    assert engine.dropped_target_rows == 2
    assert len(engine.train_X) == 38
    assert all(c.status == "done" for c in result.candidates)

    labels = pd.DataFrame({"x": x, "label": ["a", "b"] * 19 + [None, None]})
    clf = AutoMLEngine(target_column="label", cv_folds=3)
    clf_result = clf.train(labels)
    assert clf.dropped_target_rows == 2
    assert clf_result.class_labels == ["a", "b"]  # no bogus "None"/"nan" class


def test_currency_string_target_is_coerced_for_regression():
    rng = np.random.default_rng(2)
    x = rng.uniform(1, 10, size=30)
    df = pd.DataFrame({"x": x, "price": [f"${v * 1000:,.2f}" for v in x]})

    engine = AutoMLEngine(target_column="price", problem_type="regression", cv_folds=3)
    result = engine.train(df)

    assert engine.dropped_target_rows == 0
    assert any(c.status == "done" and c.primary_score > 0.9 for c in result.candidates)


def test_slim_mode_caps_rows_folds_and_disables_boosters(monkeypatch):
    from core.automl.registry import default_n_jobs, get_models

    monkeypatch.setenv("KORTEX_SLIM", "true")
    monkeypatch.delenv("ML_N_JOBS", raising=False)
    monkeypatch.delenv("MAX_TRAIN_ROWS", raising=False)
    monkeypatch.delenv("MAX_CV_FOLDS", raising=False)

    assert default_n_jobs() == 1
    models = get_models("classification")
    assert "LightGBM" not in models
    assert "XGBoost" not in models
    assert models["RandomForest"].n_jobs == 1

    rng = np.random.default_rng(9)
    df = pd.DataFrame({"x": rng.normal(size=60), "y": ["a", "b"] * 30})
    engine = AutoMLEngine(target_column="y", cv_folds=5, max_train_rows=20, max_cv_folds=3)
    res = engine.train(df)

    assert len(engine.train_X) == 20
    assert all(len(c.cv_scores) == 3 for c in res.candidates if c.status == "done")
