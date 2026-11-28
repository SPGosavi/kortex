"""Recipe executors — pure pandas, zero sklearn.

One function per allowlisted op in :mod:`core.recipe.schema`. Nothing here
imports sklearn, FastAPI, or Django, so the entire cleaning layer is testable
with plain DataFrames and no ML stack in the loop.

---------------------------------------------------------------------------
The fit / transform split
---------------------------------------------------------------------------

Ops come in two flavours, and conflating them is how leakage happens:

* **Stateless** — ``transform(df, step)`` is a pure function. Dropping a column
  needs no knowledge of the data.
* **Stateful** — ``fit(df, step) -> state`` learns parameters from the training
  data, then ``transform(df, step, state)`` replays them. An imputation median,
  an encoder vocabulary, a scaler's variance.

Stateful ops MUST be fit on training data only, inside the CV fold. The
compiler (``compiler.py``) enforces that; this module just exposes the two
halves so it can.

---------------------------------------------------------------------------
Why auto-detection is stateful
---------------------------------------------------------------------------

``coerce_numeric`` with ``strip_pattern="auto"`` resolves *which* pattern wins
by measuring parse success across the whole training column. That decision is
pinned in state and replayed verbatim at inference.

This is not a micro-optimisation. A prediction request carries one row. Running
auto-detection on one row would pick a pattern essentially at random, and
``"$1,200"`` parsed as CURRENCY (1200.0) versus UNIT_SUFFIX (1.0) differs by
three orders of magnitude. The model would receive silently wrong inputs and
still happily return a confident prediction.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.recipe.schema import (
    AggregateByExpr,
    AggregateFn,
    ArithmeticExpr,
    ArithmeticOp,
    BinningExpr,
    ClipOutliersStep,
    CoerceDatetimeStep,
    CoerceNumericStep,
    ColumnExpr,
    ComparisonOp,
    DateDiffExpr,
    DatePart,
    DatePartExpr,
    DeriveStep,
    DropColumnsStep,
    DropDuplicatesStep,
    DropRowsNaStep,
    EncodeMethod,
    EncodeStep,
    Expr,
    FilterRowsStep,
    ImputeStep,
    ImputeStrategy,
    LiteralExpr,
    MathExpr,
    MathFn,
    OutlierMethod,
    Recipe,
    RenameStep,
    ScaleMethod,
    ScaleStep,
    Stage,
    StringLengthExpr,
    StripPattern,
    TargetEncodeStep,
    TimeUnit,
)

__all__ = [
    "OpExecutionError",
    "StepState",
    "apply_reshape_step",
    "apply_reshape_steps",
    "coerce_numeric_series",
    "fit_step",
    "fit_transform_step",
    "transform_step",
]

StepState = dict[str, Any]
"""Learned parameters for one stateful step. Lives inside the fitted pipeline."""


class OpExecutionError(RuntimeError):
    """An op failed at runtime on real data (as opposed to failing validation)."""

    def __init__(self, step_id: str, op: str, message: str) -> None:
        self.step_id = step_id
        self.op = op
        super().__init__(f"step '{step_id}' ({op}): {message}")


def _require_columns(df: pd.DataFrame, cols: list[str], step) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise OpExecutionError(step.id, step.op, f"missing column(s) {missing}")


# ═══════════════════════════════════════════════════════════════════════════════
# Numeric coercion — the adaptive heuristic, ported and pinned
# ═══════════════════════════════════════════════════════════════════════════════
#
# The legacy implementation compared `pd.to_numeric` against a regex-stripped
# variant and kept whichever produced more valid values, committing only if the
# success ratio cleared 0.4. That instinct was right; it is generalised here
# into a set of named patterns that can be scored independently and then pinned.

_CURRENCY_SYMBOLS = r"[$€£¥₹₽¢]"
_MAGNITUDE_FACTORS = {"k": 1e3, "m": 1e6, "b": 1e9, "t": 1e12}


def _as_str(s: pd.Series) -> pd.Series:
    return s.astype("string")


def _p_plain(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _p_thousands_sep(s: pd.Series) -> pd.Series:
    return pd.to_numeric(_as_str(s).str.replace(r"[,\s_]", "", regex=True), errors="coerce")


def _p_currency(s: pd.Series) -> pd.Series:
    t = _as_str(s).str.strip()
    # Accounting negatives: "(1,200)" -> "-1,200"
    t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    t = t.str.replace(_CURRENCY_SYMBOLS, "", regex=True)
    t = t.str.replace(r"[,\s_]", "", regex=True)
    # Trailing currency codes: "1200 USD"
    t = t.str.replace(r"(?i)[a-z]{3}$", "", regex=True)
    return pd.to_numeric(t, errors="coerce")


def _p_percent(s: pd.Series) -> pd.Series:
    t = _as_str(s).str.strip()
    has_pct = t.str.contains("%", na=False)
    t = t.str.replace("%", "", regex=False).str.replace(r"[,\s]", "", regex=True)
    out = pd.to_numeric(t, errors="coerce")
    # Only divide where a '%' was actually present, so a mixed column does not
    # silently rescale its already-fractional values.
    return out.where(~has_pct, out / 100.0)


def _p_magnitude(s: pd.Series) -> pd.Series:
    t = _as_str(s).str.strip().str.replace(r"[,\s]", "", regex=True)
    m = t.str.extract(r"^(-?\d*\.?\d+)\s*([KkMmBbTt])$")
    base = pd.to_numeric(m[0], errors="coerce")
    factor = m[1].str.lower().map(_MAGNITUDE_FACTORS)
    return base * factor


def _p_unit_suffix(s: pd.Series) -> pd.Series:
    """Leading number, trailing anything: ``"16GB"`` -> 16, ``"1920x1080"`` -> 1920."""
    t = _as_str(s).str.strip().str.replace(r"[,\s]", "", regex=True)
    lead = t.str.extract(r"^(-?\d*\.?\d+)", expand=False)
    return pd.to_numeric(lead, errors="coerce")


_PATTERN_FNS = {
    StripPattern.CURRENCY: _p_currency,
    StripPattern.PERCENT: _p_percent,
    StripPattern.THOUSANDS_SEP: _p_thousands_sep,
    StripPattern.MAGNITUDE: _p_magnitude,
    StripPattern.UNIT_SUFFIX: _p_unit_suffix,
}

# Ordered most-conservative first so ties resolve toward the least destructive
# interpretation. `plain` is not in the enum — it is the implicit baseline.
_AUTO_ORDER = [
    StripPattern.THOUSANDS_SEP,
    StripPattern.CURRENCY,
    StripPattern.PERCENT,
    StripPattern.MAGNITUDE,
    StripPattern.UNIT_SUFFIX,
]


def _success_ratio(original: pd.Series, parsed: pd.Series) -> float:
    """Fraction of originally-non-null values that survived parsing."""
    denom = int(original.notna().sum())
    if denom == 0:
        return 0.0
    return float(parsed.notna().sum()) / denom


def coerce_numeric_series(
    s: pd.Series,
    pattern: StripPattern = StripPattern.AUTO,
    min_success_ratio: float = 0.4,
) -> tuple[pd.Series, StripPattern | None, float]:
    """Coerce one column to numeric.

    Returns ``(result, resolved_pattern, ratio)``. ``resolved_pattern`` is None
    when the column was left untouched — either it was already numeric, or no
    pattern cleared ``min_success_ratio``.

    The threshold is the important part. Without it, a genuinely categorical
    column like ``region`` gets mangled into mostly-NaN by UNIT_SUFFIX and the
    signal is destroyed silently.
    """
    if pd.api.types.is_numeric_dtype(s):
        return s, None, 1.0

    plain = _p_plain(s)
    best_ratio = _success_ratio(s, plain)
    best_pattern: StripPattern | None = None
    best_result = plain

    if pattern != StripPattern.AUTO:
        try:
            candidate = _PATTERN_FNS[pattern](s)
        except (ValueError, TypeError, AttributeError):
            candidate = plain
        ratio = _success_ratio(s, candidate)
        # Explicit pattern is honoured if it clears the bar, even when `plain`
        # happens to score higher — the user asked for it.
        if ratio >= min_success_ratio:
            return candidate, pattern, ratio
        return s, None, ratio

    for candidate_pattern in _AUTO_ORDER:
        try:
            candidate = _PATTERN_FNS[candidate_pattern](s)
        except (ValueError, TypeError, AttributeError):
            continue
        ratio = _success_ratio(s, candidate)
        if ratio > best_ratio:
            best_ratio, best_pattern, best_result = ratio, candidate_pattern, candidate

    if best_ratio < min_success_ratio:
        return s, None, best_ratio
    return best_result, best_pattern, best_ratio


# ═══════════════════════════════════════════════════════════════════════════════
# Derive DSL evaluator
# ═══════════════════════════════════════════════════════════════════════════════
#
# Recursive, tag-dispatched. No eval, no exec, no string expressions. An
# unrecognised node raises rather than falling through to something permissive.

_DATE_PART_ACCESSORS = {
    DatePart.YEAR: lambda d: d.dt.year,
    DatePart.MONTH: lambda d: d.dt.month,
    DatePart.DAY: lambda d: d.dt.day,
    DatePart.HOUR: lambda d: d.dt.hour,
    DatePart.DAY_OF_WEEK: lambda d: d.dt.dayofweek,
    DatePart.DAY_OF_YEAR: lambda d: d.dt.dayofyear,
    DatePart.QUARTER: lambda d: d.dt.quarter,
    DatePart.WEEK_OF_YEAR: lambda d: d.dt.isocalendar().week.astype("Float64"),
    DatePart.IS_WEEKEND: lambda d: (d.dt.dayofweek >= 5).astype("Int64"),
}

_TIME_UNIT_SECONDS = {
    TimeUnit.SECONDS: 1.0,
    TimeUnit.MINUTES: 60.0,
    TimeUnit.HOURS: 3600.0,
    TimeUnit.DAYS: 86400.0,
    TimeUnit.WEEKS: 604800.0,
    TimeUnit.MONTHS: 2629800.0,  # mean Gregorian month
    TimeUnit.YEARS: 31557600.0,  # mean Julian year
}

_AGG_FNS = {
    AggregateFn.MEAN: "mean",
    AggregateFn.MEDIAN: "median",
    AggregateFn.SUM: "sum",
    AggregateFn.COUNT: "count",
    AggregateFn.MIN: "min",
    AggregateFn.MAX: "max",
    AggregateFn.STD: "std",
}


def _to_datetime(df: pd.DataFrame, col: str) -> pd.Series:
    s = df[col]
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    return pd.to_datetime(s, errors="coerce")


def _eval_expr(df: pd.DataFrame, expr: Expr, state: StepState, fit: bool) -> pd.Series:
    """Evaluate an expression node. When ``fit`` is True, learn into ``state``."""

    if isinstance(expr, ColumnExpr):
        if expr.name not in df.columns:
            raise OpExecutionError("<expr>", "derive", f"unknown column '{expr.name}'")
        return df[expr.name]

    if isinstance(expr, LiteralExpr):
        return pd.Series(expr.value, index=df.index)

    if isinstance(expr, ArithmeticExpr):
        left = _eval_expr(df, expr.left, state.setdefault("left", {}), fit)
        right = _eval_expr(df, expr.right, state.setdefault("right", {}), fit)
        left = pd.to_numeric(left, errors="coerce")
        right = pd.to_numeric(right, errors="coerce")
        if expr.op is ArithmeticOp.ADD:
            return left + right
        if expr.op is ArithmeticOp.SUBTRACT:
            return left - right
        if expr.op is ArithmeticOp.MULTIPLY:
            return left * right
        if expr.op is ArithmeticOp.DIVIDE:
            # Produce null on divide-by-zero rather than inf. inf survives
            # imputation and then blows up the scaler.
            return left.divide(right.replace(0, np.nan))
        raise OpExecutionError("<expr>", "derive", f"unhandled arithmetic op {expr.op}")

    if isinstance(expr, MathExpr):
        v = pd.to_numeric(_eval_expr(df, expr.operand, state.setdefault("operand", {}), fit),
                          errors="coerce")
        if expr.fn is MathFn.LOG:
            return pd.Series(np.log1p(v.where(v > -1)), index=df.index)
        if expr.fn is MathFn.SQRT:
            return pd.Series(np.sqrt(v.where(v >= 0)), index=df.index)
        if expr.fn is MathFn.SQUARE:
            return v.pow(2)
        if expr.fn is MathFn.ABS:
            return v.abs()
        if expr.fn is MathFn.RECIPROCAL:
            return pd.Series(1.0, index=df.index).divide(v.replace(0, np.nan))
        raise OpExecutionError("<expr>", "derive", f"unhandled math fn {expr.fn}")

    if isinstance(expr, DatePartExpr):
        d = _to_datetime(df, expr.column)
        return _DATE_PART_ACCESSORS[expr.part](d).astype("Float64")

    if isinstance(expr, DateDiffExpr):
        start = _to_datetime(df, expr.start)
        if expr.end is not None:
            end = _to_datetime(df, expr.end)
        else:
            # "now" is not reproducible, so pin a reference at fit time and
            # replay it at inference. Otherwise the same row yields a different
            # feature value tomorrow than it did today.
            if fit:
                state["reference"] = pd.Timestamp.utcnow().tz_localize(None)
            ref = state.get("reference")
            if ref is None:
                raise OpExecutionError("<expr>", "derive", "date_diff used before fit")
            end = pd.Series(ref, index=df.index)
        delta = (end - start).dt.total_seconds()
        return delta / _TIME_UNIT_SECONDS[expr.unit]

    if isinstance(expr, StringLengthExpr):
        return df[expr.column].astype("string").str.len().astype("Float64")

    if isinstance(expr, BinningExpr):
        v = pd.to_numeric(df[expr.column], errors="coerce")
        if expr.quantiles is not None:
            if fit:
                edges = np.unique(
                    np.nanquantile(v.dropna(), np.linspace(0, 1, expr.quantiles + 1))
                )
                state["edges"] = edges.tolist()
            edges = state.get("edges")
            if edges is None:
                raise OpExecutionError("<expr>", "derive", "quantile binning used before fit")
        else:
            edges = list(expr.edges or [])
        if len(edges) < 2:
            return pd.Series(np.nan, index=df.index, dtype="Float64")
        labels = expr.labels if expr.labels and len(expr.labels) == len(edges) - 1 else False
        binned = pd.cut(v, bins=edges, labels=labels, include_lowest=True, duplicates="drop")
        return binned.astype("string") if labels else binned.cat.codes.replace(-1, np.nan)

    if isinstance(expr, AggregateByExpr):
        keys = list(expr.group_by)
        if fit:
            grouped = df.groupby(keys, dropna=False)[expr.value_column].agg(_AGG_FNS[expr.fn])
            state["mapping"] = grouped
            state["global"] = float(
                pd.to_numeric(df[expr.value_column], errors="coerce").agg(_AGG_FNS[expr.fn])
            )
        mapping = state.get("mapping")
        if mapping is None:
            raise OpExecutionError("<expr>", "derive", "aggregate_by used before fit")
        idx = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else pd.Index(df[keys[0]])
        # Unseen groups at inference fall back to the global aggregate rather
        # than producing NaN that the downstream imputer would have to guess at.
        return pd.Series(mapping.reindex(idx).to_numpy(), index=df.index).fillna(
            state.get("global", np.nan)
        )

    raise OpExecutionError("<expr>", "derive", f"unhandled node {type(expr).__name__}")


# ═══════════════════════════════════════════════════════════════════════════════
# RESHAPE ops — row-level, train-time only
# ═══════════════════════════════════════════════════════════════════════════════

_COMPARISON_MASKS = {
    ComparisonOp.EQ: lambda s, v: s == v,
    ComparisonOp.NEQ: lambda s, v: s != v,
    ComparisonOp.GT: lambda s, v: s > v,
    ComparisonOp.GTE: lambda s, v: s >= v,
    ComparisonOp.LT: lambda s, v: s < v,
    ComparisonOp.LTE: lambda s, v: s <= v,
    ComparisonOp.IN: lambda s, v: s.isin(v),
    ComparisonOp.NOT_IN: lambda s, v: ~s.isin(v),
    ComparisonOp.IS_NULL: lambda s, v: s.isna(),
    ComparisonOp.NOT_NULL: lambda s, v: s.notna(),
}


def apply_reshape_step(df: pd.DataFrame, step) -> pd.DataFrame:
    """Apply one row-level op. Never called at inference — see schema docstring."""
    if step.stage is not Stage.RESHAPE:
        raise OpExecutionError(step.id, step.op, "not a reshape op")

    if isinstance(step, DropRowsNaStep):
        subset = step.columns or None
        if subset:
            _require_columns(df, subset, step)
        return df.dropna(subset=subset, how=step.how)

    if isinstance(step, DropDuplicatesStep):
        if step.subset:
            _require_columns(df, step.subset, step)
        return df.drop_duplicates(subset=step.subset or None, keep=step.keep)

    if isinstance(step, FilterRowsStep):
        _require_columns(df, [step.column], step)
        mask = _COMPARISON_MASKS[step.comparison](df[step.column], step.value)
        mask = mask.fillna(False).astype(bool)
        if step.negate:
            mask = ~mask
        return df[mask]

    raise OpExecutionError(step.id, step.op, "unhandled reshape op")


def apply_reshape_steps(df: pd.DataFrame, recipe: Recipe) -> pd.DataFrame:
    """Run every enabled RESHAPE step, in order. Train-time only."""
    out = df
    for step in recipe.reshape_steps:
        out = apply_reshape_step(out, step)
    return out.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TRANSFORM ops — fit / transform pairs
# ═══════════════════════════════════════════════════════════════════════════════


def _infer_datetime_format(s: pd.Series, dayfirst: bool = False) -> str | None:
    """Infer a concrete strptime format from non-null values so it can be pinned."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return None
    non_null = s.dropna().astype("string").str.strip()
    if len(non_null) == 0:
        return None
    sample = non_null.iloc[:200]

    slash_dash = (
        ["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y", "%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%m-%d-%y"]
        if dayfirst
        else ["%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%m-%d-%y", "%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y"]
    )
    candidates = [
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%d",
        "%Y/%m/%d %H:%M:%S",
        *slash_dash,
        "%b %d, %Y",
        "%d %b %Y",
        "%B %d, %Y",
        "%d %B %Y",
    ]
    best_fmt: str | None = None
    best_ratio = 0.0
    for fmt in candidates:
        parsed = pd.to_datetime(sample, format=fmt, errors="coerce")
        ratio = float(parsed.notna().sum()) / len(sample)
        if ratio == 1.0:
            return fmt
        if ratio > best_ratio:
            best_ratio, best_fmt = ratio, fmt
    return best_fmt if best_ratio >= 0.5 else None


def fit_step(df: pd.DataFrame, step, y: pd.Series | None = None) -> StepState:
    """Learn parameters from training data. Returns state for :func:`transform_step`."""
    state: StepState = {}

    if isinstance(step, CoerceNumericStep):
        _require_columns(df, step.columns, step)
        resolved: dict[str, str | None] = {}
        for col in step.columns:
            parsed, pattern, _ratio = coerce_numeric_series(
                df[col], step.strip_pattern, step.min_success_ratio
            )
            if step.errors == "raise":
                if not pd.api.types.is_numeric_dtype(df[col]) and pattern is None and df[col].notna().any():
                    raise OpExecutionError(
                        step.id, step.op, f"column '{col}' could not be coerced to numeric"
                    )
                if (parsed.isna() & df[col].notna()).any():
                    raise OpExecutionError(
                        step.id, step.op, f"column '{col}' contains unparseable numeric values"
                    )
            resolved[col] = pattern.value if pattern else None
        state["patterns"] = resolved
        return state

    if isinstance(step, CoerceDatetimeStep):
        _require_columns(df, step.columns, step)
        formats: dict[str, str | None] = {}
        for col in step.columns:
            formats[col] = step.format if step.format is not None else _infer_datetime_format(
                df[col], dayfirst=step.dayfirst
            )
        state["formats"] = formats
        return state

    if isinstance(step, ImputeStep):
        _require_columns(df, step.columns, step)
        fills: dict[str, Any] = {}
        for col in step.columns:
            s = df[col]
            if step.strategy is ImputeStrategy.MEAN:
                fills[col] = float(pd.to_numeric(s, errors="coerce").mean())
            elif step.strategy is ImputeStrategy.MEDIAN:
                fills[col] = float(pd.to_numeric(s, errors="coerce").median())
            elif step.strategy is ImputeStrategy.MOST_FREQUENT:
                modes = s.mode(dropna=True)
                fills[col] = modes.iloc[0] if len(modes) else None
            elif step.strategy is ImputeStrategy.CONSTANT:
                fills[col] = step.fill_value
            else:  # ffill / bfill need no learned state
                fills[col] = None
        state["fill_values"] = fills
        return state

    if isinstance(step, EncodeStep):
        _require_columns(df, step.columns, step)
        vocab: dict[str, list] = {}
        freqs: dict[str, dict] = {}
        for col in step.columns:
            s = df[col].astype("string")
            counts = s.value_counts(dropna=True)
            if step.max_categories is not None and len(counts) > step.max_categories:
                counts = counts.head(step.max_categories)
            vocab[col] = counts.index.tolist()
            if step.method is EncodeMethod.FREQUENCY:
                total = int(s.notna().sum()) or 1
                freqs[col] = (counts / total).to_dict()
        state["vocab"] = vocab
        state["frequencies"] = freqs
        return state

    if isinstance(step, TargetEncodeStep):
        if y is None:
            raise OpExecutionError(step.id, step.op, "target encoding requires y")
        _require_columns(df, step.columns, step)
        y_num = pd.to_numeric(pd.Series(y).reset_index(drop=True), errors="coerce")
        prior = float(y_num.mean())
        mappings: dict[str, dict] = {}
        for col in step.columns:
            s = df[col].astype("string").reset_index(drop=True)
            grp = y_num.groupby(s, dropna=True)
            agg = grp.agg(["mean", "count"])
            # Smoothing shrinks rare categories toward the prior. Without it a
            # category with 2 rows memorises its own target.
            smoothed = (agg["mean"] * agg["count"] + prior * step.smoothing) / (
                agg["count"] + step.smoothing
            )
            mappings[col] = smoothed.to_dict()
        state["mappings"] = mappings
        state["prior"] = prior
        return state

    if isinstance(step, ScaleStep):
        _require_columns(df, step.columns, step)
        params: dict[str, tuple[float, float]] = {}
        for col in step.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            if step.method is ScaleMethod.STANDARD:
                center, spread = float(v.mean()), float(v.std(ddof=0))
            elif step.method is ScaleMethod.MINMAX:
                center, spread = float(v.min()), float(v.max() - v.min())
            elif step.method is ScaleMethod.ROBUST:
                q1, q3 = float(v.quantile(0.25)), float(v.quantile(0.75))
                center, spread = float(v.median()), q3 - q1
            else:  # MAXABS
                center, spread = 0.0, float(v.abs().max())
            params[col] = (center, spread if spread and np.isfinite(spread) else 1.0)
        state["params"] = params
        return state

    if isinstance(step, ClipOutliersStep):
        _require_columns(df, step.columns, step)
        bounds: dict[str, tuple[float, float]] = {}
        for col in step.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            if step.method is OutlierMethod.IQR:
                q1, q3 = v.quantile(0.25), v.quantile(0.75)
                iqr = q3 - q1
                lo, hi = q1 - step.factor * iqr, q3 + step.factor * iqr
            elif step.method is OutlierMethod.ZSCORE:
                mu, sd = v.mean(), v.std(ddof=0) or 1.0
                lo, hi = mu - step.factor * sd, mu + step.factor * sd
            else:  # QUANTILE
                lo, hi = v.quantile(step.lower_quantile), v.quantile(step.upper_quantile)
            bounds[col] = (float(lo), float(hi))
        state["bounds"] = bounds
        return state

    if isinstance(step, DeriveStep):
        expr_state: StepState = {}
        _eval_expr(df, step.expr, expr_state, fit=True)
        state["expr"] = expr_state
        return state

    # Stateless: drop_columns, rename
    return state


def transform_step(df: pd.DataFrame, step, state: StepState | None = None) -> pd.DataFrame:
    """Apply one column-level op using previously-learned state."""
    state = state or {}
    if step.stage is not Stage.TRANSFORM:
        raise OpExecutionError(step.id, step.op, "not a transform op")

    out = df.copy()

    if isinstance(step, DropColumnsStep):
        return out.drop(columns=[c for c in step.columns if c in out.columns])

    if isinstance(step, RenameStep):
        return out.rename(columns=step.mapping)

    if isinstance(step, CoerceNumericStep):
        patterns = state.get("patterns", {})
        for col in step.columns:
            if col not in out.columns:
                continue
            orig = out[col]
            pinned = patterns.get(col)
            if pinned is None:
                # Either already numeric, or nothing cleared the threshold at
                # fit time. Fall back to a plain parse; never re-detect.
                if not pd.api.types.is_numeric_dtype(orig):
                    parsed = _p_plain(orig)
                    if step.errors == "raise" and (parsed.isna() & orig.notna()).any():
                        raise OpExecutionError(
                            step.id, step.op, f"column '{col}' contains unparseable numeric values"
                        )
                    if _success_ratio(orig, parsed) >= step.min_success_ratio:
                        out[col] = parsed
                continue
            parsed = _PATTERN_FNS[StripPattern(pinned)](orig)
            if step.errors == "raise" and (parsed.isna() & orig.notna()).any():
                raise OpExecutionError(
                    step.id, step.op, f"column '{col}' contains unparseable numeric values"
                )
            out[col] = parsed
        return out

    if isinstance(step, CoerceDatetimeStep):
        formats = state.get("formats", {})
        for col in step.columns:
            if col in out.columns:
                fmt = formats.get(col, step.format)
                if fmt is not None:
                    out[col] = pd.to_datetime(out[col], format=fmt, errors="coerce")
                else:
                    out[col] = pd.to_datetime(
                        out[col], dayfirst=step.dayfirst, errors="coerce"
                    )
        return out

    if isinstance(step, ImputeStep):
        fills = state.get("fill_values", {})
        for col in step.columns:
            if col not in out.columns:
                continue
            if step.add_indicator:
                out[f"{col}_was_missing"] = out[col].isna().astype("int8")
            if step.strategy is ImputeStrategy.FORWARD_FILL:
                out[col] = out[col].ffill()
            elif step.strategy is ImputeStrategy.BACKWARD_FILL:
                out[col] = out[col].bfill()
            else:
                fill = fills.get(col)
                if fill is not None and not (isinstance(fill, float) and np.isnan(fill)):
                    out[col] = out[col].fillna(fill)
        return out

    if isinstance(step, EncodeStep):
        vocab = state.get("vocab", {})
        for col in step.columns:
            if col not in out.columns:
                continue
            s = out[col].astype("string")
            known = vocab.get(col, [])

            if step.method is EncodeMethod.ONEHOT:
                for level in known:
                    out[f"{col}__{level}"] = (s == level).astype("int8")
                if step.max_categories is not None:
                    out[f"{col}__other__"] = (~s.isin(known) & s.notna()).astype("int8")
                out = out.drop(columns=[col])

            elif step.method is EncodeMethod.ORDINAL:
                order = {v: i for i, v in enumerate(step.ordered_categories or known)}
                out[col] = s.map(order).astype("Float64")

            elif step.method is EncodeMethod.FREQUENCY:
                freqs = state.get("frequencies", {}).get(col, {})
                out[col] = s.map(freqs).astype("Float64").fillna(0.0)

        return out

    if isinstance(step, TargetEncodeStep):
        mappings = state.get("mappings", {})
        prior = state.get("prior", 0.0)
        for col in step.columns:
            if col not in out.columns:
                continue
            s = out[col].astype("string")
            out[col] = s.map(mappings.get(col, {})).astype("Float64").fillna(prior)
        return out

    if isinstance(step, ScaleStep):
        params = state.get("params", {})
        for col in step.columns:
            if col not in out.columns:
                continue
            center, spread = params.get(col, (0.0, 1.0))
            out[col] = (pd.to_numeric(out[col], errors="coerce") - center) / (spread or 1.0)
        return out

    if isinstance(step, ClipOutliersStep):
        bounds = state.get("bounds", {})
        for col in step.columns:
            if col not in out.columns:
                continue
            lo, hi = bounds.get(col, (None, None))
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(lower=lo, upper=hi)
        return out

    if isinstance(step, DeriveStep):
        out[step.name] = _eval_expr(out, step.expr, state.get("expr", {}), fit=False)
        if step.drop_inputs:
            out = out.drop(columns=[c for c in step.input_columns() if c in out.columns])
        return out

    raise OpExecutionError(step.id, step.op, "unhandled transform op")


def fit_transform_step(
    df: pd.DataFrame, step, y: pd.Series | None = None
) -> tuple[pd.DataFrame, StepState]:
    """Fit then transform.

    Target encoding overrides this in the compiler to emit out-of-fold values
    on the training pass; see :class:`compiler.StepTransformer`.
    """
    state = fit_step(df, step, y=y)
    return transform_step(df, step, state), state
