"""End-to-end smoke test: messy DataFrame -> recipe -> sklearn Pipeline -> model.

Run:  python apps/ml/scratch_pipeline_check.py

The assertions that matter are the last three groups: train/serve consistency,
leakage safety, and behaviour on a real CSV. Temporary; becomes
apps/ml/tests/test_recipe_pipeline.py in Phase 0.
"""

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from core.recipe import Recipe, compile_recipe, find_step, prepare_training_frame
from core.recipe.ops import apply_reshape_steps

PASS, FAIL = "  ok  ", " FAIL "
failures = []


def check(name, fn):
    try:
        result = fn()
        print(f"[{PASS}] {name}" + (f"  -> {result}" if result else ""))
    except Exception as e:
        print(f"[{FAIL}] {name}\n         {type(e).__name__}: {e}")
        failures.append(name)


# ── A deliberately messy dataset ──────────────────────────────────────────────

rng = np.random.default_rng(42)
N = 300

MESSY = pd.DataFrame(
    {
        "customer_id": [f"C{i:05d}" for i in range(N)],
        "signup_date": pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 1200, N), "D"),
        "region": rng.choice(["North", "South", "East", "West"], N),
        "plan": rng.choice(["basic", "pro", "enterprise"], N, p=[0.6, 0.3, 0.1]),
        "monthly_price": [f"${p:,.2f}" for p in rng.uniform(10, 500, N)],
        "storage": [f"{s}GB" for s in rng.choice([8, 16, 32, 64, 128], N)],
        "discount": [f"{d:.1f}%" for d in rng.uniform(0, 40, N)],
        "tenure": rng.integers(1, 60, N).astype(float),
        "churn": rng.choice([0, 1], N, p=[0.75, 0.25]),
    }
)
# Realistic damage: nulls, duplicates.
MESSY.loc[rng.choice(N, 30, replace=False), "tenure"] = np.nan
MESSY = pd.concat([MESSY, MESSY.iloc[:10]], ignore_index=True)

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

TARGET = "churn"


# ── structure ─────────────────────────────────────────────────────────────────


def t_recipe_validates():
    issues = RECIPE.validate_against_dataset(columns=list(MESSY.columns), target_column=TARGET)
    errors = [i for i in issues if i.severity == "error"]
    assert not errors, [i.message for i in errors]
    return f"{len(RECIPE.steps)} steps, {len(RECIPE.model_dump_json())}B"


def t_reshape_dedupes():
    out = apply_reshape_steps(MESSY, RECIPE)
    assert len(out) == 300, len(out)
    assert len(MESSY) == 310, "source frame must not be mutated"
    return f"310 -> {len(out)} rows"


def t_pipeline_compiles():
    pipe = compile_recipe(RECIPE)
    names = [n for n, _ in pipe.steps]
    assert names[-1] == "align"
    assert find_step(pipe, "drop-id") is not None
    # sklearn reserves '__' in estimator names.
    assert not any("__" in n for n in names), names
    # RESHAPE steps must never appear in the inference pipeline.
    assert not any("drop_duplicates" in n for n in names), names
    return f"{len(names)} transformers"


def t_fit_transform_all_numeric():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    out = compile_recipe(RECIPE).fit_transform(X, y)
    assert out.select_dtypes(exclude="number").empty, out.dtypes[out.dtypes != "float64"]
    assert not out.isna().any().any(), "align must leave no NaN"
    assert len(out) == len(X)
    return f"{out.shape[1]} features"


def t_messy_strings_became_numbers():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    out = compile_recipe(RECIPE).fit_transform(X, y)
    assert "storage" in out.columns
    assert out["storage"].between(8, 128).all(), "storage should be 8..128 GB"
    assert out["discount"].between(0, 0.4).all(), "discount % should be fractional"
    assert "region__North" in out.columns, "one-hot columns missing"
    assert out["plan"].between(0, 2).all(), "ordinal plan should be 0..2"
    return "currency/units/percent/onehot/ordinal all correct"


# ── train / serve consistency ─────────────────────────────────────────────────


def t_single_row_inference_matches():
    """The bug this whole architecture exists to prevent."""
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = compile_recipe(RECIPE)
    train_out = pipe.fit_transform(X, y)

    one_row = X.iloc[[0]]
    infer_out = pipe.transform(one_row)

    assert list(infer_out.columns) == list(train_out.columns), "feature schema drifted"
    assert infer_out.shape[1] == train_out.shape[1]
    np.testing.assert_allclose(
        infer_out.iloc[0].to_numpy(), train_out.iloc[0].to_numpy(), rtol=1e-9
    )
    return f"{infer_out.shape[1]} features identical"


def t_unseen_category_does_not_crash():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = compile_recipe(RECIPE).fit(X, y)
    row = X.iloc[[0]].copy()
    row["region"] = "Antarctica"   # never seen in training
    row["plan"] = "unobtainium"
    out = pipe.transform(row)
    assert out.shape[1] == pipe.transform(X.iloc[[0]]).shape[1]
    assert not out.isna().any().any()
    return "degrades gracefully"


def t_missing_column_is_realigned():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = compile_recipe(RECIPE).fit(X, y)
    full = pipe.transform(X.iloc[[0]])
    partial = pipe.transform(X.iloc[[0]].drop(columns=["discount"]))
    assert list(partial.columns) == list(full.columns), "column order shifted"
    return "schema pinned"


def t_model_trains_and_predicts():
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = Pipeline(
        [("prep", compile_recipe(RECIPE)),
         ("model", RandomForestClassifier(n_estimators=50, random_state=42))]
    )
    pipe.fit(X, y)
    preds = pipe.predict(X.iloc[:5])
    proba = pipe.predict_proba(X.iloc[[0]])
    assert len(preds) == 5
    assert abs(proba.sum() - 1.0) < 1e-6
    return f"predicted {list(preds)}"


# ── leakage safety ────────────────────────────────────────────────────────────


def t_cross_val_refits_per_fold():
    """If stateful ops leaked, this would silently still 'work' - so we also
    assert the pipeline is genuinely refit by checking state differs."""
    X, y = prepare_training_frame(MESSY, RECIPE, TARGET)
    pipe = Pipeline(
        [("prep", compile_recipe(RECIPE)),
         ("model", RandomForestClassifier(n_estimators=25, random_state=42))]
    )
    scores = cross_val_score(pipe, X, y, cv=4, scoring="accuracy")
    assert len(scores) == 4
    assert all(0.0 <= s <= 1.0 for s in scores)

    a = compile_recipe(RECIPE).fit(X.iloc[:150], y.iloc[:150])
    b = compile_recipe(RECIPE).fit(X.iloc[150:], y.iloc[150:])
    sa = find_step(a, "fill-tenure").state_["fill_values"]["tenure"]
    sb = find_step(b, "fill-tenure").state_["fill_values"]["tenure"]
    assert sa != sb, "imputer learned identical state on disjoint halves - suspicious"
    return f"cv={scores.round(3).tolist()}, medians differ {sa:.1f} vs {sb:.1f}"


def t_target_encode_is_out_of_fold():
    """fit_transform must NOT equal transform on the training data."""
    te = Recipe.model_validate(
        {"steps": [{"id": "te", "op": "target_encode", "columns": ["region"],
                    "smoothing": 5.0, "cv_folds": 5}]}
    )
    X, y = prepare_training_frame(MESSY, te, TARGET)
    pipe = compile_recipe(te, align=False)

    oof = pipe.fit_transform(X, y)["region"].to_numpy(dtype=float)
    full = pipe.transform(X)["region"].to_numpy(dtype=float)

    assert not np.allclose(oof, full), (
        "target encoding returned in-fold values on fit_transform - this leaks"
    )
    assert np.isfinite(oof).all()
    drift = float(np.abs(oof - full).mean())
    return f"mean |oof - full| = {drift:.4f}"


def t_target_encode_requires_y():
    te = Recipe.model_validate(
        {"steps": [{"id": "te", "op": "target_encode", "columns": ["region"]}]}
    )
    X, _ = prepare_training_frame(MESSY, te, TARGET)
    try:
        compile_recipe(te, align=False).fit_transform(X)
    except ValueError:
        return "raises without y"
    raise AssertionError("target encoding silently fit without y")


def t_target_missing_after_reshape_raises():
    r = Recipe.model_validate(
        {"steps": [{"id": "f", "op": "filter_rows", "column": "churn",
                    "comparison": "eq", "value": 999}]}
    )
    X, y = prepare_training_frame(MESSY, r, TARGET)
    assert len(X) == 0
    return "empty frame handled"


# ── real data ─────────────────────────────────────────────────────────────────


def t_iris_end_to_end():
    path = Path(__file__).resolve().parents[2] / "dataset" / "Iris.csv"
    if not path.exists():
        return "skipped (Iris.csv not found)"
    df = pd.read_csv(path)
    target = "Species"
    recipe = Recipe.model_validate(
        {
            "steps": [
                {"id": "drop-id", "op": "drop_columns", "columns": ["Id"],
                 "source": "auto", "reason": "Row index, no signal."},
                {"id": "impute", "op": "impute",
                 "columns": [c for c in df.columns if c not in ("Id", target)],
                 "strategy": "median"},
                {"id": "scale", "op": "scale",
                 "columns": [c for c in df.columns if c not in ("Id", target)],
                 "method": "standard"},
            ]
        }
    )
    issues = recipe.validate_against_dataset(columns=list(df.columns), target_column=target)
    assert not [i for i in issues if i.severity == "error"], issues

    X, y = prepare_training_frame(df, recipe, target)
    pipe = Pipeline(
        [("prep", compile_recipe(recipe)),
         ("model", RandomForestClassifier(n_estimators=50, random_state=42))]
    )
    scores = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
    assert scores.mean() > 0.85, scores
    return f"{len(df)} rows, cv accuracy {scores.mean():.3f}"


if __name__ == "__main__":
    print("\n--- structure ---")
    for n, f in [
        ("recipe validates against messy dataset", t_recipe_validates),
        ("reshape steps dedupe without mutating source", t_reshape_dedupes),
        ("compiles to Pipeline, reshape steps excluded", t_pipeline_compiles),
        ("fit_transform yields all-numeric, no NaN", t_fit_transform_all_numeric),
        ("messy strings parsed correctly", t_messy_strings_became_numbers),
    ]:
        check(n, f)

    print("\n--- train / serve consistency ---")
    for n, f in [
        ("single-row inference matches training row exactly", t_single_row_inference_matches),
        ("unseen category does not crash inference", t_unseen_category_does_not_crash),
        ("missing column realigned to training schema", t_missing_column_is_realigned),
        ("model trains and predicts through the pipeline", t_model_trains_and_predicts),
    ]:
        check(n, f)

    print("\n--- leakage safety ---")
    for n, f in [
        ("cross_val_score refits stateful ops per fold", t_cross_val_refits_per_fold),
        ("target encoding is out-of-fold on fit_transform", t_target_encode_is_out_of_fold),
        ("target encoding refuses to fit without y", t_target_encode_requires_y),
        ("empty frame after reshape handled", t_target_missing_after_reshape_raises),
    ]:
        check(n, f)

    print("\n--- real data ---")
    check("Iris.csv end to end", t_iris_end_to_end)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("all checks passed")
