"""Declarative cleaning + feature recipes.

Public surface:

    from core.recipe import Recipe, compile_recipe, prepare_training_frame

Module layout:

    schema.py    typed op allowlist, guardrails, LLM tool schema
    ops.py       pure-pandas executors (fit/transform pairs). No sklearn.
    compiler.py  Recipe -> sklearn Pipeline. Owns the leakage guarantees.

Typical use::

    X, y = prepare_training_frame(df, recipe, target_column="churn")
    pipe = Pipeline([("prep", compile_recipe(recipe)), ("model", RandomForest())])
    scores = cross_val_score(pipe, X, y)   # stateful ops refit per fold
"""

from core.recipe.compiler import (
    AlignColumns,
    StepTransformer,
    TargetEncodeTransformer,
    compile_recipe,
    find_step,
    prepare_training_frame,
)
from core.recipe.ops import (
    OpExecutionError,
    apply_reshape_step,
    apply_reshape_steps,
    coerce_numeric_series,
    fit_step,
    transform_step,
)
from core.recipe.schema import (
    Recipe,
    RecipeStep,
    RecipeValidationError,
    Stage,
    StepSource,
    ValidationIssue,
)

__all__ = [
    # schema
    "Recipe",
    "RecipeStep",
    "RecipeValidationError",
    "Stage",
    "StepSource",
    "ValidationIssue",
    # ops
    "OpExecutionError",
    "apply_reshape_step",
    "apply_reshape_steps",
    "coerce_numeric_series",
    "fit_step",
    "transform_step",
    # compiler
    "AlignColumns",
    "StepTransformer",
    "TargetEncodeTransformer",
    "compile_recipe",
    "find_step",
    "prepare_training_frame",
]
