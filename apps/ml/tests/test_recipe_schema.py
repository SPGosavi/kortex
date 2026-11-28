"""Tests for core.recipe.schema — validation, guardrails, and LLM tool schema."""

import pytest
from pydantic import ValidationError

from core.recipe import Recipe, Stage, StepSource
from core.recipe.schema import RecipeValidationError

COLUMNS = ["customer_id", "signup_date", "region", "monthly_price", "tenure", "churn"]

REALISTIC = {
    "schema_version": 1,
    "steps": [
        {
            "id": "drop-id",
            "op": "drop_columns",
            "columns": ["customer_id"],
            "source": "ai",
            "reason": "Unique per row, carries no signal and invites memorisation.",
        },
        {"id": "dedupe", "op": "drop_duplicates"},
        {
            "id": "price-num",
            "op": "coerce_numeric",
            "columns": ["monthly_price"],
            "strip_pattern": "currency",
            "source": "auto",
            "reason": "Profiler detected currency formatting.",
        },
        {"id": "dates", "op": "coerce_datetime", "columns": ["signup_date"]},
        {
            "id": "tenure-months",
            "op": "derive",
            "name": "tenure_months",
            "expr": {"kind": "date_diff", "start": "signup_date", "unit": "months"},
        },
        {
            "id": "rev-per-month",
            "op": "derive",
            "name": "revenue_per_month",
            "expr": {
                "kind": "arithmetic",
                "op": "divide",
                "left": {"kind": "column", "name": "monthly_price"},
                "right": {"kind": "column", "name": "tenure"},
            },
            "source": "ai",
            "reason": "Ratio features often beat their raw components.",
        },
        {
            "id": "fill-tenure",
            "op": "impute",
            "columns": ["tenure"],
            "strategy": "median",
            "add_indicator": True,
        },
        {"id": "enc-region", "op": "encode", "columns": ["region"], "method": "onehot"},
        {"id": "scale-num", "op": "scale", "columns": ["monthly_price"], "method": "robust"},
    ],
}


def test_parses_realistic_recipe():
    r = Recipe.model_validate(REALISTIC)
    assert len(r.steps) == 9


def test_stage_partition_is_disjoint():
    r = Recipe.model_validate(REALISTIC)
    reshape = {s.id for s in r.reshape_steps}
    transform = {s.id for s in r.transform_steps}
    assert reshape == {"dedupe"}
    assert "scale-num" in transform
    assert not (reshape & transform)


def test_stateful_flags_correct():
    r = Recipe.model_validate(REALISTIC)
    by_id = {s.id: s for s in r.steps}
    assert by_id["fill-tenure"].stateful is True
    assert by_id["enc-region"].stateful is True
    assert by_id["drop-id"].stateful is False
    assert by_id["rev-per-month"].is_stateful() is False
    assert by_id["tenure-months"].is_stateful() is False


def test_column_simulation_without_data():
    r = Recipe.model_validate(REALISTIC)
    out = r.resulting_columns(set(COLUMNS))
    assert "customer_id" not in out
    assert "tenure_months" in out
    assert "revenue_per_month" in out
    assert "tenure_was_missing" in out
    assert "churn" in out


def test_realistic_recipe_validates_clean():
    r = Recipe.model_validate(REALISTIC)
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    errors = [i for i in issues if i.severity == "error"]
    assert not errors


def test_fingerprint_ignores_prose_catches_semantics():
    a = Recipe.model_validate(REALISTIC)
    mutated = {**REALISTIC, "steps": [dict(s) for s in REALISTIC["steps"]]}
    mutated["steps"][0]["reason"] = "Completely different wording, same semantics."
    b = Recipe.model_validate(mutated)
    assert a.fingerprint() == b.fingerprint()

    mutated2 = {**REALISTIC, "steps": [dict(s) for s in REALISTIC["steps"]]}
    mutated2["steps"][8] = {**mutated2["steps"][8], "method": "standard"}
    c = Recipe.model_validate(mutated2)
    assert a.fingerprint() != c.fingerprint()


def test_rejects_unknown_op():
    with pytest.raises(ValidationError):
        Recipe.model_validate({"steps": [{"id": "x", "op": "exec_python", "code": "rm -rf /"}]})


def test_rejects_extra_field():
    with pytest.raises(ValidationError):
        Recipe.model_validate(
            {"steps": [{"id": "x", "op": "drop_columns", "columns": ["a"], "sneaky": "payload"}]}
        )


def test_ai_step_requires_reason():
    with pytest.raises(ValidationError):
        Recipe.model_validate(
            {"steps": [{"id": "x", "op": "drop_columns", "columns": ["a"], "source": "ai"}]}
        )


def test_duplicate_ids_rejected():
    with pytest.raises(ValidationError):
        Recipe.model_validate(
            {
                "steps": [
                    {"id": "dup", "op": "drop_columns", "columns": ["a"]},
                    {"id": "dup", "op": "drop_columns", "columns": ["b"]},
                ]
            }
        )


def test_ordinal_encode_requires_order():
    with pytest.raises(ValidationError):
        Recipe.model_validate(
            {"steps": [{"id": "x", "op": "encode", "columns": ["size"], "method": "ordinal"}]}
        )


def test_filter_value_shape_enforced():
    Recipe.model_validate(
        {
            "steps": [
                {"id": "a", "op": "filter_rows", "column": "region", "comparison": "in", "value": ["US", "EU"]}
            ]
        }
    )
    with pytest.raises(ValidationError):
        Recipe.model_validate(
            {
                "steps": [
                    {"id": "a", "op": "filter_rows", "column": "region", "comparison": "in", "value": "US"}
                ]
            }
        )


def test_target_drop_is_error():
    r = Recipe.model_validate({"steps": [{"id": "x", "op": "drop_columns", "columns": ["churn"]}]})
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    assert any("drops the target" in i.message and i.severity == "error" for i in issues)


def test_target_leakage_via_derive_detected():
    r = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "leak",
                    "op": "derive",
                    "name": "churn_x2",
                    "expr": {
                        "kind": "arithmetic",
                        "op": "multiply",
                        "left": {"kind": "column", "name": "churn"},
                        "right": {"kind": "literal", "value": 2},
                    },
                }
            ]
        }
    )
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    assert any("leaks the answer" in i.message for i in issues)


def test_use_after_drop_detected():
    r = Recipe.model_validate(
        {
            "steps": [
                {"id": "a", "op": "drop_columns", "columns": ["region"]},
                {"id": "b", "op": "encode", "columns": ["region"], "method": "onehot"},
            ]
        }
    )
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    assert any("unknown column" in i.message and i.severity == "error" for i in issues)


def test_bulk_drop_blocked():
    r = Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "nuke",
                    "op": "drop_columns",
                    "columns": ["customer_id", "signup_date", "region", "monthly_price"],
                    "source": "ai",
                    "reason": "Over-eager suggestion used as a test fixture.",
                }
            ]
        }
    )
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    assert any("of the dataset" in i.message and i.severity == "error" for i in issues)


def test_strict_raises():
    r = Recipe.model_validate({"steps": [{"id": "x", "op": "scale", "columns": ["nope"]}]})
    with pytest.raises(RecipeValidationError):
        r.validate_against_dataset(columns=COLUMNS, target_column="churn", strict=True)


def test_llm_tool_schema_exposes_exact_allowlist():
    s = Recipe.llm_tool_schema()
    assert "$defs" in s
    ops = {
        d["properties"]["op"]["const"]
        for d in s["$defs"].values()
        if "properties" in d and "op" in d.get("properties", {}) and "const" in d["properties"]["op"]
    }
    expected = {
        "drop_rows_na",
        "drop_duplicates",
        "filter_rows",
        "drop_columns",
        "rename",
        "coerce_numeric",
        "coerce_datetime",
        "impute",
        "encode",
        "target_encode",
        "scale",
        "clip_outliers",
        "derive",
    }
    assert ops == expected
    for d in s["$defs"].values():
        assert "stage" not in d.get("properties", {})
        assert "stateful" not in d.get("properties", {})
