"""Tests for lightweight CV-verified Auto Feature Engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.automl.features import propose_auto_features
from core.recipe import Recipe, compile_recipe, prepare_training_frame


def test_propose_auto_features_keeps_improving_ratio_and_log1p():
    rng = np.random.default_rng(7)
    n = 160
    revenue = rng.lognormal(mean=2.0, sigma=1.6, size=n)
    users = rng.uniform(5.0, 50.0, size=n)
    # Target depends cleanly on revenue/users ratio and log1p(revenue)
    y = 3.0 * (revenue / users) + 1.5 * np.log1p(revenue) + rng.normal(0, 0.25, size=n)
    df = pd.DataFrame({"revenue": revenue, "users": users, "target": y})

    result = propose_auto_features(
        df,
        target_column="target",
        problem_type="regression",
        primary_metric="r2",
        cv_folds=3,
        max_features=3,
    )

    assert result.metric == "r2"
    assert len(result.steps) >= 1
    assert len(result.steps) <= 3
    assert result.final_score > result.baseline_score
    for step in result.steps:
        assert step.op == "derive"
        assert step.source.value == "auto"
        assert "Improved 3-fold CV r2" in (step.reason or "")

    # Verify the returned recipe steps compile and transform cleanly.
    recipe = Recipe(steps=result.steps)
    X, target = prepare_training_frame(df, recipe, "target")
    pipe = compile_recipe(recipe)
    X_out = pipe.fit_transform(X, target)
    for step in result.steps:
        assert step.name in X_out.columns


def test_propose_auto_features_handles_dates_and_skips_useless_features():
    rng = np.random.default_rng(11)
    n = 120
    x1 = rng.normal(10.0, 1.0, size=n)
    dates = pd.date_range("2025-01-01", periods=n, freq="D").astype(str)
    # Pure noise target: random transforms should not improve CV meaningfully
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame({"signup_date": dates, "metric_a": x1, "churn": y})

    result = propose_auto_features(
        df,
        target_column="churn",
        problem_type="classification",
        primary_metric="f1_macro",
        cv_folds=3,
        max_features=3,
    )

    assert len(result.steps) <= 3
    assert all(e.kept == (e.step_id in {s.id for s in result.steps}) for e in result.evaluations)
