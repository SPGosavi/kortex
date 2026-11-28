"""Kortex AutoML core package."""

from core.automl.engine import (
    AutoMLEngine,
    ModelResult,
    ProblemInference,
    ProblemType,
    TargetSuggestion,
    TrainingResult,
    infer_problem_type,
    suggest_target_columns,
)
from core.automl.registry import get_models

__all__ = [
    "AutoMLEngine",
    "ModelResult",
    "ProblemInference",
    "ProblemType",
    "TargetSuggestion",
    "TrainingResult",
    "get_models",
    "infer_problem_type",
    "suggest_target_columns",
]
