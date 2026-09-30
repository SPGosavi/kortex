"""Declarative cleaning + feature recipes.

Public surface:

    from core.recipe import Recipe, RecipeStep, Stage, StepSource

Module layout (``compiler`` and ``ops`` are the next things to build):

    schema.py    THIS FILE'S PACKAGE  — typed op allowlist + guardrails
    ops.py       TODO — one pure `(df, step) -> df` function per op
    compiler.py  TODO — Recipe -> sklearn ColumnTransformer
"""

from core.recipe.schema import (
    Recipe,
    RecipeStep,
    RecipeValidationError,
    Stage,
    StepSource,
    ValidationIssue,
)

__all__ = [
    "Recipe",
    "RecipeStep",
    "RecipeValidationError",
    "Stage",
    "StepSource",
    "ValidationIssue",
]
