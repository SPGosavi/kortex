"""Structured dataset profiling — returns JSON-serializable profiles, never text blobs."""

from __future__ import annotations

import re
from contextlib import suppress
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from core.automl.engine import suggest_target_columns
from core.recipe.ops import coerce_numeric_series
from core.recipe.schema import StripPattern

SemanticType = Literal[
    "id",
    "categorical",
    "numeric",
    "datetime",
    "text",
    "currency",
    "boolean",
]

_ID_NAME_RE = re.compile(r"(^id$|_id$|^uuid$|^guid$|_key$|_code$)", re.IGNORECASE)
_CURRENCY_RE = re.compile(r"[$€£¥₹₽¢]")


class NumericSummary(BaseModel):
    min: float
    max: float
    mean: float
    median: float
    std: float
    q25: float
    q75: float
    histogram_edges: list[float]
    histogram_counts: list[int]


class ValueCount(BaseModel):
    value: str
    count: int
    pct: float


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    semantic_type: SemanticType
    null_count: int
    null_pct: float
    unique_count: int
    unique_pct: float
    sample_values: list[Any]
    numeric_summary: NumericSummary | None = None
    top_values: list[ValueCount] = []
    warnings: list[str] = []


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    duplicate_rows: int
    memory_bytes: int
    columns: list[ColumnProfile]
    target_suggestions: list[dict[str, Any]] = []


def _infer_semantic_type(name: str, s: pd.Series, n_rows: int) -> SemanticType:
    non_null = s.dropna()
    n_valid = len(non_null)
    n_unique = int(non_null.nunique()) if n_valid else 0

    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"

    if n_valid > 0 and n_unique <= 2:
        vals = {str(v).strip().lower() for v in non_null.unique()}
        if vals <= {"0", "1", "0.0", "1.0", "true", "false", "yes", "no", "y", "n"}:
            return "boolean"

    if pd.api.types.is_numeric_dtype(s):
        if n_rows >= 20 and n_unique == n_rows and _ID_NAME_RE.search(name):
            return "id"
        if pd.api.types.is_integer_dtype(s) and n_rows >= 20 and n_unique == n_rows:
            return "id"
        if n_unique <= 15 and not pd.api.types.is_float_dtype(s):
            return "categorical"
        return "numeric"

    # String / object / categorical
    str_vals = non_null.astype("string")
    if n_valid > 0:
        sample = str_vals.iloc[:200]
        if sample.str.contains(_CURRENCY_RE, regex=True).mean() >= 0.4:
            return "currency"
        _, pattern, ratio = coerce_numeric_series(sample, StripPattern.AUTO, min_success_ratio=0.6)
        if pattern is StripPattern.CURRENCY:
            return "currency"
        if ratio >= 0.8 and pattern is not None:
            return "numeric"

        # Check datetime strings
        with suppress(ValueError, TypeError, OverflowError):
            parsed_dt = pd.to_datetime(sample, errors="coerce", format="mixed")
            if float(parsed_dt.notna().mean()) >= 0.8:
                return "datetime"

    if n_rows >= 20 and n_unique / max(1, n_valid) >= 0.95:
        avg_len = float(str_vals.str.len().mean()) if n_valid else 0.0
        if _ID_NAME_RE.search(name) or avg_len <= 36:
            return "id"
        return "text"

    if n_valid > 0 and float(str_vals.str.len().mean()) > 60 and n_unique > 20:
        return "text"

    return "categorical"


def _numeric_summary(s: pd.Series) -> NumericSummary | None:
    num = pd.to_numeric(s, errors="coerce").dropna()
    if len(num) == 0:
        return None
    arr = num.to_numpy(dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return None
    counts, edges = np.histogram(arr, bins=min(12, max(1, int(np.sqrt(len(arr))))))
    return NumericSummary(
        min=float(np.min(arr)),
        max=float(np.max(arr)),
        mean=float(np.mean(arr)),
        median=float(np.median(arr)),
        std=float(np.std(arr)),
        q25=float(np.quantile(arr, 0.25)),
        q75=float(np.quantile(arr, 0.75)),
        histogram_edges=[float(x) for x in edges],
        histogram_counts=[int(c) for c in counts],
    )


def profile_dataframe(df: pd.DataFrame) -> DatasetProfile:
    """Compute a structured, UI- and LLM-ready profile of ``df``."""
    n_rows = len(df)
    columns: list[ColumnProfile] = []

    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        null_pct = round(null_count / n_rows, 4) if n_rows else 0.0
        unique_count = int(s.nunique(dropna=True))
        unique_pct = round(unique_count / max(1, n_rows - null_count), 4) if n_rows else 0.0
        semantic = _infer_semantic_type(str(col), s, n_rows)

        samples = [
            None if pd.isna(v) else (v.item() if hasattr(v, "item") else str(v) if isinstance(v, pd.Timestamp) else v)
            for v in s.dropna().head(5).tolist()
        ]

        warnings: list[str] = []
        if null_pct > 0.3:
            warnings.append(f"{null_pct:.0%} missing values")
        if unique_count <= 1:
            warnings.append("constant column (no variance)")
        if semantic == "id":
            warnings.append("likely identifier; consider dropping it before training")

        num_summary = _numeric_summary(s) if semantic in ("numeric", "currency") else None
        top_values: list[ValueCount] = []
        if semantic in ("categorical", "boolean", "id"):
            vc = s.dropna().astype("string").value_counts().head(8)
            denom = max(1, n_rows - null_count)
            top_values = [
                ValueCount(value=str(k), count=int(v), pct=round(int(v) / denom, 4))
                for k, v in vc.items()
            ]

        columns.append(
            ColumnProfile(
                name=str(col),
                dtype=str(s.dtype),
                semantic_type=semantic,
                null_count=null_count,
                null_pct=null_pct,
                unique_count=unique_count,
                unique_pct=unique_pct,
                sample_values=samples,
                numeric_summary=num_summary,
                top_values=top_values,
                warnings=warnings,
            )
        )

    suggestions = [
        {
            "column": sg.column,
            "problem_type": sg.problem_type,
            "confidence": sg.confidence,
            "reason": sg.reason,
        }
        for sg in suggest_target_columns(df)
    ]

    return DatasetProfile(
        row_count=n_rows,
        column_count=len(df.columns),
        duplicate_rows=int(df.duplicated().sum()) if n_rows else 0,
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        columns=columns,
        target_suggestions=suggestions,
    )
