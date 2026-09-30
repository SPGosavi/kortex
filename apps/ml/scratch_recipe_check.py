"""Smoke test for the recipe schema draft.

Run:  python apps/ml/scratch_recipe_check.py

Temporary. Replaced by apps/ml/tests/test_recipe_schema.py once pytest is wired
up in Phase 0.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from pydantic import ValidationError

from core.recipe import Recipe, Stage, StepSource
from core.recipe.schema import RecipeValidationError

PASS, FAIL = "  ok  ", " FAIL "
failures = []


def check(name, fn):
    try:
        fn()
        print(f"[{PASS}] {name}")
    except Exception as e:
        print(f"[{FAIL}] {name}\n         {type(e).__name__}: {e}")
        failures.append(name)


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
        {"id": "fill-tenure", "op": "impute", "columns": ["tenure"], "strategy": "median",
         "add_indicator": True},
        {"id": "enc-region", "op": "encode", "columns": ["region"], "method": "onehot"},
        {"id": "scale-num", "op": "scale", "columns": ["monthly_price"], "method": "robust"},
    ],
}


def t_parses():
    r = Recipe.model_validate(REALISTIC)
    assert len(r.steps) == 9, len(r.steps)


def t_stage_partition():
    r = Recipe.model_validate(REALISTIC)
    reshape = {s.id for s in r.reshape_steps}
    transform = {s.id for s in r.transform_steps}
    assert reshape == {"dedupe"}, reshape
    assert "scale-num" in transform and "dedupe" not in transform
    # The whole point: no step may be in both.
    assert not (reshape & transform)


def t_stateful_flags():
    r = Recipe.model_validate(REALISTIC)
    by_id = {s.id: s for s in r.steps}
    assert by_id["fill-tenure"].stateful is True
    assert by_id["enc-region"].stateful is True
    assert by_id["drop-id"].stateful is False
    # Expression-level statefulness is finer-grained than the ClassVar.
    assert by_id["rev-per-month"].is_stateful() is False
    assert by_id["tenure-months"].is_stateful() is False


def t_column_simulation():
    r = Recipe.model_validate(REALISTIC)
    out = r.resulting_columns(set(COLUMNS))
    assert "customer_id" not in out
    assert "tenure_months" in out
    assert "revenue_per_month" in out
    assert "tenure_was_missing" in out
    assert "churn" in out


def t_validates_clean():
    r = Recipe.model_validate(REALISTIC)
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    errors = [i for i in issues if i.severity == "error"]
    assert not errors, [i.message for i in errors]


def t_fingerprint_ignores_prose():
    a = Recipe.model_validate(REALISTIC)
    mutated = {**REALISTIC, "steps": [dict(s) for s in REALISTIC["steps"]]}
    mutated["steps"][0]["reason"] = "Completely different wording, same semantics."
    b = Recipe.model_validate(mutated)
    assert a.fingerprint() == b.fingerprint(), "reason should not bust the cache"

    mutated2 = {**REALISTIC, "steps": [dict(s) for s in REALISTIC["steps"]]}
    mutated2["steps"][8] = {**mutated2["steps"][8], "method": "standard"}
    c = Recipe.model_validate(mutated2)
    assert a.fingerprint() != c.fingerprint(), "semantic change must bust the cache"


# ── guardrails ────────────────────────────────────────────────────────────────


def t_rejects_unknown_op():
    try:
        Recipe.model_validate({"steps": [{"id": "x", "op": "exec_python", "code": "rm -rf /"}]})
    except ValidationError:
        return
    raise AssertionError("unknown op was accepted")


def t_rejects_extra_field():
    try:
        Recipe.model_validate(
            {"steps": [{"id": "x", "op": "drop_columns", "columns": ["a"], "sneaky": "payload"}]}
        )
    except ValidationError:
        return
    raise AssertionError("extra field was accepted")


def t_ai_step_needs_reason():
    try:
        Recipe.model_validate(
            {"steps": [{"id": "x", "op": "drop_columns", "columns": ["a"], "source": "ai"}]}
        )
    except ValidationError:
        return
    raise AssertionError("AI step without a reason was accepted")


def t_duplicate_ids_rejected():
    try:
        Recipe.model_validate(
            {
                "steps": [
                    {"id": "dup", "op": "drop_columns", "columns": ["a"]},
                    {"id": "dup", "op": "drop_columns", "columns": ["b"]},
                ]
            }
        )
    except ValidationError:
        return
    raise AssertionError("duplicate step ids were accepted")


def t_ordinal_requires_order():
    try:
        Recipe.model_validate(
            {"steps": [{"id": "x", "op": "encode", "columns": ["size"], "method": "ordinal"}]}
        )
    except ValidationError:
        return
    raise AssertionError("ordinal encode without ordered_categories was accepted")


def t_target_drop_is_error():
    r = Recipe.model_validate(
        {"steps": [{"id": "x", "op": "drop_columns", "columns": ["churn"]}]}
    )
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    assert any("drops the target" in i.message and i.severity == "error" for i in issues), issues


def t_target_leakage_detected():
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
    assert any("leaks the answer" in i.message for i in issues), issues


def t_use_after_drop_detected():
    r = Recipe.model_validate(
        {
            "steps": [
                {"id": "a", "op": "drop_columns", "columns": ["region"]},
                {"id": "b", "op": "encode", "columns": ["region"], "method": "onehot"},
            ]
        }
    )
    issues = r.validate_against_dataset(columns=COLUMNS, target_column="churn")
    assert any("unknown column" in i.message and i.severity == "error" for i in issues), issues


def t_bulk_drop_blocked():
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
    assert any("of the dataset" in i.message and i.severity == "error" for i in issues), issues


def t_strict_raises():
    r = Recipe.model_validate({"steps": [{"id": "x", "op": "scale", "columns": ["nope"]}]})
    try:
        r.validate_against_dataset(columns=COLUMNS, target_column="churn", strict=True)
    except RecipeValidationError:
        return
    raise AssertionError("strict=True did not raise")


def t_filter_value_shape():
    Recipe.model_validate(
        {"steps": [{"id": "a", "op": "filter_rows", "column": "region",
                    "comparison": "in", "value": ["US", "EU"]}]}
    )
    try:
        Recipe.model_validate(
            {"steps": [{"id": "a", "op": "filter_rows", "column": "region",
                        "comparison": "in", "value": "US"}]}
        )
    except ValidationError:
        return
    raise AssertionError("comparison 'in' accepted a scalar")


def t_llm_schema_generates():
    s = Recipe.llm_tool_schema()
    assert "$defs" in s
    ops = {
        d["properties"]["op"]["const"]
        for d in s["$defs"].values()
        if "properties" in d and "op" in d.get("properties", {}) and "const" in d["properties"]["op"]
    }
    expected = {
        "drop_rows_na", "drop_duplicates", "filter_rows", "drop_columns", "rename",
        "coerce_numeric", "coerce_datetime", "impute", "encode", "target_encode",
        "scale", "clip_outliers", "derive",
    }
    assert ops == expected, f"missing={expected - ops} extra={ops - expected}"
    # ClassVars must not leak into the LLM-facing schema.
    for d in s["$defs"].values():
        assert "stage" not in d.get("properties", {}), "stage leaked into LLM schema"
        assert "stateful" not in d.get("properties", {}), "stateful leaked into LLM schema"


if __name__ == "__main__":
    print("\n--- structure ---")
    for n, f in [
        ("parses realistic recipe", t_parses),
        ("reshape/transform partition is disjoint", t_stage_partition),
        ("stateful flags correct", t_stateful_flags),
        ("column simulation without data", t_column_simulation),
        ("realistic recipe validates clean", t_validates_clean),
        ("fingerprint ignores prose, catches semantics", t_fingerprint_ignores_prose),
    ]:
        check(n, f)

    print("\n--- guardrails (LLM containment) ---")
    for n, f in [
        ("rejects unknown op", t_rejects_unknown_op),
        ("rejects extra field", t_rejects_extra_field),
        ("AI step requires a reason", t_ai_step_needs_reason),
        ("rejects duplicate step ids", t_duplicate_ids_rejected),
        ("ordinal encode requires explicit order", t_ordinal_requires_order),
        ("filter_rows value shape enforced", t_filter_value_shape),
    ]:
        check(n, f)

    print("\n--- dataset-aware guardrails ---")
    for n, f in [
        ("dropping the target is an error", t_target_drop_is_error),
        ("target leakage via derive detected", t_target_leakage_detected),
        ("use-after-drop detected", t_use_after_drop_detected),
        ("bulk column drop blocked", t_bulk_drop_blocked),
        ("strict=True raises", t_strict_raises),
    ]:
        check(n, f)

    print("\n--- LLM interface ---")
    check("tool schema exposes exactly the allowlist", t_llm_schema_generates)

    print()
    if failures:
        print(f"{len(failures)} FAILED: {failures}")
        sys.exit(1)
    print("all checks passed")
    r = Recipe.model_validate(REALISTIC)
    print(f"fingerprint={r.fingerprint()}  "
          f"reshape={len(r.reshape_steps)}  transform={len(r.transform_steps)}  "
          f"json={len(r.model_dump_json())}B")
