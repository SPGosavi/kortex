"""End-to-end tests for core.recipe.ops and core.recipe.compiler."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from core.recipe import Recipe, compile_recipe, find_step, prepare_training_frame
from core.recipe.ops import OpExecutionError, apply_reshape_steps, fit_step, transform_step
from core.recipe.schema import CoerceDatetimeStep, CoerceNumericStep


def _make_messy_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 300
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:05d}" for i in range(n)],
            "signup_date": pd.to_datetime("2021-01-01")
            + pd.to_timedelta(rng.integers(0, 1200, n), "D"),
            "region": rng.choice(["North", "South", "East", "West"], n),
            "plan": rng.choice(["basic", "pro", "enterprise"], n, p=[0.6, 0.3, 0.1]),
            "monthly_price": [f"${p:,.2f}" for p in rng.uniform(10, 500, n)],
            "storage": [f"{s}GB" for s in rng.choice([8, 16, 32, 64, 128], n)],
            "discount": [f"{d:.1f}%" for d in rng.uniform(0, 40, n)],
            "tenure": rng.integers(1, 60, n).astype(float),
            "churn": rng.choice([0, 1], n, p=[0.75, 0.25]),
        }
    )
    df.loc[rng.choice(n, 30, replace=False), "tenure"] = np.nan
    return pd.concat([df, df.iloc[:10]], ignore_index=True)


MESSY = _make_messy_df()
TARGET = "churn"

RECIPE = Recipe.model_validate(
    {
        "steps": [
            {"id": "dedupe", "op": "drop_duplicates"},
            {
                "id": "drop-id",
                "op": "drop_columns",
                "columns": ["customer_id"],
                "source": "ai",
                "reason": "Unique per row; the model would memorise it.",
            },
            {"id": "price", "op": "coerce_numeric", "columns": ["monthly_price"]},
            {"id": "storage", "op": "coerce_numeric", "columns": ["storage"]},
            {"id": "disc", "op": "coerce_numeric", "columns": ["discount"]},
            {"id": "dates", "op": "coerce_datetime", "columns": ["signup_date"], "format": None},
            {
                "id": "tenure-days",
                "op": "derive",
                "name": "days_since_signup",
                "expr": {"kind": "date_diff", "start": "signup_date", "unit": "days"},
            },
            {"id": "drop-raw-date", "op": "drop_columns", "columns": ["signup_date"]},
            {
                "id": "rev-per-month",
                "op": "derive",
                "name": "revenue_per_tenure",
                "expr": {
                    "kind": "arithmetic",
                    "op": "divide",
                    "left": {"kind": "column", "name": "monthly_price"},
                    "right": {"kind": "column", "name": "tenure"},
                },
                "source": "ai",
                "reason": "Ratio features frequently beat their raw components.",
            },
            {
                "id": "fill-tenure",
                "op": "impute",
                "columns": ["tenure", "revenue_per_tenure"],
                "strategy": "median",
                "add_indicator": True,
            },
            {"id": "enc-region", "op": "encode", "columns": ["region"], "method": "onehot"},
            {
                "id": "enc-plan",
                "op": "encode",
                "columns": ["plan"],
                "method": "ordinal",
                "ordered_categories": ["basic", "pro", "enterprise"],
            },
            {"id": "clip", "op": "clip_outliers", "columns": ["monthly_price"], "method": "iqr"},
            {
                "id": "scale",
                "op": "scale",
                "columns": ["monthly_price", "tenure", "days_since_signup"],
                "method": "robust",
            },
        ]
    }
)


def test_recipe_validates_against_messy():
    issues = RECIPE.validate_against_dataset(columns=list(MESSY.columns), target_column=TARGET)
    assert not [i for i in issues if i.severity == "error"]


def test_reshape_dedupes_without_mutating_source():
    out = apply_reshape_steps(MESSY, RECIPE)
    assert len(out) == 300
    assert len(MESSY) == 310


def test_pipeline_compiles_and_excludes_reshape():
    pipe = compile_recipe(RECIPE)
    names = [n for n, _ in pipe.steps]
    assert names[-1] == "align"
    assert find_step(pipe, "drop-id") is not None
    assert not any("__" in n for n in names)
    assert not any("drop_duplicates" in n for n in names)


def test_fit_transform_all_numeric_no_nan():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    out = compile_recipe(RECIPE).fit_transform(X, y)
    assert out.select_dtypes(exclude="number").empty
    assert not out.isna().any().any()
    assert len(out) == len(X)


def test_messy_strings_became_numbers():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    out = compile_recipe(RECIPE).fit_transform(X, y)
    assert out["storage"].between(8, 128).all()
    assert out["discount"].between(0, 0.4).all()
    assert "region__North" in out.columns
    assert out["plan"].between(0, 2).all()


def test_single_row_inference_matches_training_row():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = compile_recipe(RECIPE)
    train_out = pipe.fit_transform(X, y)
    infer_out = pipe.transform(X.iloc[[0]])
    assert list(infer_out.columns) == list(train_out.columns)
    np.testing.assert_allclose(infer_out.iloc[0].to_numpy(), train_out.iloc[0].to_numpy(), rtol=1e-9)


def test_unseen_category_does_not_crash():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = compile_recipe(RECIPE).fit(X, y)
    row = X.iloc[[0]].copy()
    row["region"] = "Antarctica"
    row["plan"] = "unobtainium"
    out = pipe.transform(row)
    assert out.shape[1] == pipe.transform(X.iloc[[0]]).shape[1]
    assert not out.isna().any().any()


def test_missing_column_is_realigned():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = compile_recipe(RECIPE).fit(X, y)
    full = pipe.transform(X.iloc[[0]])
    partial = pipe.transform(X.iloc[[0]].drop(columns=["discount"]))
    assert list(partial.columns) == list(full.columns)


def test_model_trains_and_predicts():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = Pipeline(
        [("prep", compile_recipe(RECIPE)), ("model", RandomForestClassifier(n_estimators=50, random_state=42))]
    )
    pipe.fit(X, y)
    preds = pipe.predict(X.iloc[:5])
    proba = pipe.predict_proba(X.iloc[[0]])
    assert len(preds) == 5
    assert abs(proba.sum() - 1.0) < 1e-6


def test_cross_val_refits_per_fold():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = Pipeline(
        [("prep", compile_recipe(RECIPE)), ("model", RandomForestClassifier(n_estimators=25, random_state=42))]
    )
    scores = cross_val_score(pipe, X, y, cv=4, scoring="accuracy")
    assert len(scores) == 4
    assert all(0.0 <= s <= 1.0 for s in scores)

    a = compile_recipe(RECIPE).fit(X.iloc[:150], y.iloc[:150])
    b = compile_recipe(RECIPE).fit(X.iloc[150:], y.iloc[150:])
    sa = find_step(a, "fill-tenure").state_["fill_values"]["tenure"]
    sb = find_step(b, "fill-tenure").state_["fill_values"]["tenure"]
    assert sa != sb


def test_target_encode_is_out_of_fold():
    te = Recipe.model_validate(
        {"steps": [{"id": "te", "op": "target_encode", "columns": ["region"], "smoothing": 5.0, "cv_folds": 5}]}
    )
    X, y = prepare_training_frame(MESSY, te, TARGET)
    pipe = compile_recipe(te, align=False)
    oof = pipe.fit_transform(X, y)["region"].to_numpy(dtype=float)
    full = pipe.transform(X)["region"].to_numpy(dtype=float)
    assert not np.allclose(oof, full)
    assert np.isfinite(oof).all()


def test_target_encode_requires_y():
    te = Recipe.model_validate({"steps": [{"id": "te", "op": "target_encode", "columns": ["region"]}]})
    X, _ = prepare_training_frame(MESSY, te, TARGET)
    with pytest.raises(ValueError):
        compile_recipe(te, align=False).fit_transform(X)


def test_empty_frame_after_reshape():
    r = Recipe.model_validate(
        {"steps": [{"id": "f", "op": "filter_rows", "column": "churn", "comparison": "eq", "value": 999}]}
    )
    X, _ = prepare_training_frame(MESSY, r, TARGET)
    assert len(X) == 0


def test_coerce_datetime_pins_inferred_format():
    train = pd.DataFrame({"dt": ["25/12/2024", "13/01/2024", "03/04/2024"]})
    step = CoerceDatetimeStep(id="dt-pin", columns=["dt"], format=None, dayfirst=True)
    state = fit_step(train, step)
    assert state["formats"]["dt"] == "%d/%m/%Y"

    # Single-row ambiguous date at inference must still resolve as April 3rd, not March 4th.
    infer = transform_step(pd.DataFrame({"dt": ["03/04/2024"]}), step, state)
    assert infer["dt"].iloc[0] == pd.Timestamp("2024-04-03")


def test_coerce_numeric_errors_raise():
    step = CoerceNumericStep(id="num-strict", columns=["price"], errors="raise")
    bad_train = pd.DataFrame({"price": ["$10", "$20", "not-a-number"]})
    with pytest.raises(OpExecutionError):
        fit_step(bad_train, step)

    good_train = pd.DataFrame({"price": ["$10", "$20", "$30"]})
    state = fit_step(good_train, step)
    bad_infer = pd.DataFrame({"price": ["oops"]})
    with pytest.raises(OpExecutionError):
        transform_step(bad_infer, step, state)


def test_iris_end_to_end():
    path = Path(__file__).resolve().parents[3] / "dataset" / "Iris.csv"
    if not path.exists():
        pytest.skip("Iris.csv not found")
    df = pd.read_csv(path)
    target = "Species"
    cols = [c for c in df.columns if c not in ("Id", target)]
    recipe = Recipe.model_validate(
        {
            "steps": [
                {"id": "drop-id", "op": "drop_columns", "columns": ["Id"], "source": "auto", "reason": "Row index."},
                {"id": "impute", "op": "impute", "columns": cols, "strategy": "median"},
                {"id": "scale", "op": "scale", "columns": cols, "method": "standard"},
            ]
        }
    )
    issues = recipe.validate_against_dataset(columns=list(df.columns), target_column=target)
    assert not [i for i in issues if i.severity == "error"]

    X, y = prepare_training_frame(df, recipe, target)
    pipe = Pipeline(
        [("prep", compile_recipe(recipe)), ("model", RandomForestClassifier(n_estimators=50, random_state=42))]
    )
    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    assert scores.mean() > 0.85


def test_recipe_idempotence():
    """Applying idempotent reshape and fitted transform steps twice equals applying once."""
    r = Recipe.model_validate(
        {
            "steps": [
                {"id": "dedupe", "op": "drop_duplicates"},
                {"id": "drop-id", "op": "drop_columns", "columns": ["customer_id"]},
                {"id": "price", "op": "coerce_numeric", "columns": ["monthly_price"]},
                {"id": "fill-tenure", "op": "impute", "columns": ["tenure"], "strategy": "median"},
                {"id": "clip", "op": "clip_outliers", "columns": ["monthly_price"], "method": "iqr"},
            ]
        }
    )
    once_reshape = apply_reshape_steps(MESSY, r)
    twice_reshape = apply_reshape_steps(once_reshape, r)
    pd.testing.assert_frame_equal(once_reshape, twice_reshape)

    for step in r.transform_steps:
        state = fit_step(once_reshape, step)
        once = transform_step(once_reshape, step, state)
        twice = transform_step(once, step, state)
        pd.testing.assert_frame_equal(once, twice)
        once_reshape = once
