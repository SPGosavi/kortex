"""Declarative cleaning/feature recipe schema.

This module is the **spine of the product**. Four consumers derive from it:

1. **The API** — recipes are stored as JSON on ``Dataset.recipe`` (~2 KB), replacing
   the legacy habit of pickling an entire mutated DataFrame into a ``TextField``.
2. **The compiler** (``recipe/compiler.py``) — turns a recipe into an sklearn
   ``ColumnTransformer`` so training and inference apply *provably identical*
   transforms.
3. **The LLM** — ``Recipe.model_json_schema()`` is handed to the model as a
   tool-call schema. The LLM emits *data*, never executable code.
4. **The codegen** (``core/codegen/``) — recipe -> annotated ``.py`` / ``.ipynb``.

---------------------------------------------------------------------------
Two invariants this schema exists to enforce
---------------------------------------------------------------------------

**1. Stage separation (prevents train/serve skew).**

Every op declares a :class:`Stage`:

* :attr:`Stage.RESHAPE`   — changes the *row set*. Train-time only. Dropping
  null rows is meaningless when scoring a single inference request, and
  applying it there would silently change semantics.
* :attr:`Stage.TRANSFORM` — changes *columns*. Must run at train **and**
  inference, fit on training data only.

The legacy code got this wrong in the most expensive way possible: it cleaned
the data in one view and then trained on the *original* file, silently
discarding the cleaning the user had just done. Encoding the distinction in the
type system makes that class of bug unrepresentable.

**2. Statefulness (prevents leakage).**

Ops marked :attr:`stateful` learn parameters from data (an imputation mean, an
encoder vocabulary, a scaler's variance). They MUST be fit inside the
cross-validation fold, never on the full dataset. The compiler reads
:attr:`stateful` to decide what goes inside the sklearn ``Pipeline``.

---------------------------------------------------------------------------
Security posture
---------------------------------------------------------------------------

Every model sets ``extra="forbid"``. Combined with the discriminated union on
``op``, an LLM (or a tampered API payload) cannot introduce an operation or a
field that is not explicitly allowlisted here. There is no ``eval``, no
``exec``, and no free-text expression anywhere in this schema — the
:class:`DeriveStep` DSL is a closed set of typed expression nodes.

This is what makes every AI-proposed action reviewable, diffable, and undoable.

Status: DRAFT (schema_version 1). Ops are additive; bump ``schema_version`` and
write a migration before changing or removing an existing op's semantics.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Annotated, ClassVar, Literal, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

__all__ = [
    "Recipe",
    "RecipeStep",
    "Stage",
    "StepSource",
    "ValidationIssue",
    "RecipeValidationError",
]


# ───────────────────────────────────────────────────────────────────────────────
# Primitives
# ───────────────────────────────────────────────────────────────────────────────

ColumnName = Annotated[str, StringConstraints(min_length=1, max_length=256, strip_whitespace=True)]
StepId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_-]{1,64}$")]
Scalar = Union[float, int, str, bool, None]

MAX_STEPS = 100
"""Hard cap on recipe length. Guards against runaway LLM generation."""

MAX_DROP_COLUMN_RATIO = 0.5
"""An AI suggestion may not drop more than half the columns in one recipe."""


class Stage(str, Enum):
    """When an op runs. See module docstring, invariant 1."""

    RESHAPE = "reshape"
    """Row-level. Train-time only. Never applied at inference."""

    TRANSFORM = "transform"
    """Column-level. Compiled into the sklearn Pipeline; runs at train + inference."""


class StepSource(str, Enum):
    """Provenance. Drives UI treatment and the ``AiInteraction.accepted`` metric."""

    USER = "user"
    """Explicitly configured by a human."""

    AI = "ai"
    """Proposed by the LLM. Renders as a pending diff until accepted."""

    AUTO = "auto"
    """Deterministic rule (e.g. profiler detected a currency column)."""


class ImputeStrategy(str, Enum):
    MEAN = "mean"
    MEDIAN = "median"
    MOST_FREQUENT = "most_frequent"
    CONSTANT = "constant"
    FORWARD_FILL = "ffill"
    BACKWARD_FILL = "bfill"


class EncodeMethod(str, Enum):
    ONEHOT = "onehot"
    """Low cardinality. ``handle_unknown='ignore'`` so unseen categories at
    inference degrade gracefully instead of raising."""

    ORDINAL = "ordinal"
    """Only valid when categories have a true order — see ``ordered_categories``."""

    FREQUENCY = "frequency"
    """Category -> its training frequency. Good for high cardinality, stateless
    w.r.t. the target so it cannot leak."""

    TARGET = "target"
    """Category -> mean target. Powerful and LEAKY. The compiler MUST fit this
    inside each CV fold. See ``TargetEncodeStep.smoothing``."""


class ScaleMethod(str, Enum):
    STANDARD = "standard"
    MINMAX = "minmax"
    ROBUST = "robust"
    """Median/IQR based. Prefer when outliers are present."""
    MAXABS = "maxabs"


class OutlierMethod(str, Enum):
    IQR = "iqr"
    ZSCORE = "zscore"
    QUANTILE = "quantile"


class StripPattern(str, Enum):
    """Coercion hints ported from the legacy adaptive heuristic.

    The original implementation compared ``pd.to_numeric`` against a
    regex-stripped variant and kept whichever produced more valid values, only
    committing if the success ratio cleared 0.4. That logic was genuinely good
    and is preserved in ``core/coercion.py``; these enum members let a recipe
    pin down the interpretation explicitly once detected.
    """

    AUTO = "auto"
    """Try every pattern, keep the best above the success threshold."""

    CURRENCY = "currency"
    """``"$1,200.50"`` -> ``1200.50``"""

    PERCENT = "percent"
    """``"45%"`` -> ``0.45``"""

    THOUSANDS_SEP = "thousands_sep"
    """``"1,200"`` -> ``1200``"""

    UNIT_SUFFIX = "unit_suffix"
    """``"16GB"`` -> ``16``"""

    MAGNITUDE = "magnitude"
    """``"1.2M"`` -> ``1200000``"""


class ComparisonOp(str, Enum):
    EQ = "eq"
    NEQ = "neq"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    IN = "in"
    NOT_IN = "not_in"
    IS_NULL = "is_null"
    NOT_NULL = "not_null"


class DatePart(str, Enum):
    YEAR = "year"
    MONTH = "month"
    DAY = "day"
    HOUR = "hour"
    DAY_OF_WEEK = "day_of_week"
    DAY_OF_YEAR = "day_of_year"
    QUARTER = "quarter"
    WEEK_OF_YEAR = "week_of_year"
    IS_WEEKEND = "is_weekend"


class TimeUnit(str, Enum):
    SECONDS = "seconds"
    MINUTES = "minutes"
    HOURS = "hours"
    DAYS = "days"
    WEEKS = "weeks"
    MONTHS = "months"
    YEARS = "years"


class ArithmeticOp(str, Enum):
    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"
    """Division guards against zero by producing null, never inf."""


class MathFn(str, Enum):
    LOG = "log"
    """``log1p`` under the hood — safe for zeros."""
    SQRT = "sqrt"
    SQUARE = "square"
    ABS = "abs"
    RECIPROCAL = "reciprocal"


class AggregateFn(str, Enum):
    MEAN = "mean"
    MEDIAN = "median"
    SUM = "sum"
    COUNT = "count"
    MIN = "min"
    MAX = "max"
    STD = "std"


# ───────────────────────────────────────────────────────────────────────────────
# Derive DSL — a closed set of typed expression nodes
# ───────────────────────────────────────────────────────────────────────────────
#
# This is the Phase 7 (auto feature engineering) surface. It is defined now
# because retrofitting an expression language into an established schema means
# a migration; defining it up front costs nothing.
#
# Deliberately NOT a string expression language. No eval, no pandas.query, no
# sandbox to escape from. The LLM proposes a tree of these nodes; the executor
# pattern-matches on the tag. Anything unrecognised fails schema validation
# before it ever reaches Python.


class _Expr(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ColumnExpr(_Expr):
    """Reference an existing column."""

    kind: Literal["column"] = "column"
    name: ColumnName


class LiteralExpr(_Expr):
    """A constant."""

    kind: Literal["literal"] = "literal"
    value: Scalar


class ArithmeticExpr(_Expr):
    """Binary arithmetic. ``revenue / users`` -> revenue-per-user."""

    kind: Literal["arithmetic"] = "arithmetic"
    op: ArithmeticOp
    left: Expr
    right: Expr


class MathExpr(_Expr):
    """Unary math. Useful for de-skewing heavy-tailed numerics."""

    kind: Literal["math"] = "math"
    fn: MathFn
    operand: Expr


class DatePartExpr(_Expr):
    """Extract a calendar component. The single highest-yield cheap feature."""

    kind: Literal["date_part"] = "date_part"
    column: ColumnName
    part: DatePart


class DateDiffExpr(_Expr):
    """Elapsed time between two dates, or between a date and ``now``.

    ``end=None`` means "now", which makes the feature **non-reproducible** —
    the value depends on when it was computed. The compiler pins a reference
    timestamp at fit time and reuses it at inference.
    """

    kind: Literal["date_diff"] = "date_diff"
    start: ColumnName
    end: ColumnName | None = None
    unit: TimeUnit = TimeUnit.DAYS


class StringLengthExpr(_Expr):
    kind: Literal["string_length"] = "string_length"
    column: ColumnName


class BinningExpr(_Expr):
    """Discretise a numeric column."""

    kind: Literal["binning"] = "binning"
    column: ColumnName
    edges: list[float] | None = Field(
        default=None,
        description="Explicit cut points. Mutually exclusive with `quantiles`.",
    )
    quantiles: int | None = Field(
        default=None, ge=2, le=100, description="Number of equal-frequency bins."
    )
    labels: list[str] | None = None

    @model_validator(mode="after")
    def _exactly_one_strategy(self) -> BinningExpr:
        if (self.edges is None) == (self.quantiles is None):
            raise ValueError("binning requires exactly one of `edges` or `quantiles`")
        if self.edges is not None:
            if len(self.edges) < 2:
                raise ValueError("`edges` needs at least 2 cut points")
            if list(self.edges) != sorted(self.edges):
                raise ValueError("`edges` must be strictly increasing")
            if len(set(self.edges)) != len(self.edges):
                raise ValueError("`edges` must not contain duplicates")
        n_bins = (len(self.edges) - 1) if self.edges is not None else self.quantiles
        if self.labels is not None and len(self.labels) != n_bins:
            raise ValueError(f"expected {n_bins} labels, got {len(self.labels)}")
        return self


class AggregateByExpr(_Expr):
    """Group-wise aggregate broadcast back to each row.

    ``mean(price) by category`` -> "the average price in this row's category".

    STATEFUL and leak-prone: the mapping is learned from training rows and must
    be fit inside the CV fold. Unseen groups at inference fall back to the
    global aggregate.
    """

    kind: Literal["aggregate_by"] = "aggregate_by"
    value_column: ColumnName
    group_by: list[ColumnName] = Field(min_length=1, max_length=3)
    fn: AggregateFn = AggregateFn.MEAN


Expr = Annotated[
    Union[
        ColumnExpr,
        LiteralExpr,
        ArithmeticExpr,
        MathExpr,
        DatePartExpr,
        DateDiffExpr,
        StringLengthExpr,
        BinningExpr,
        AggregateByExpr,
    ],
    Field(discriminator="kind"),
]

# Resolve the forward refs used by the recursive nodes.
ArithmeticExpr.model_rebuild()
MathExpr.model_rebuild()


def expr_columns(expr: Expr) -> set[str]:
    """Every column an expression tree touches. Used for dependency checking."""
    if isinstance(expr, ColumnExpr):
        return {expr.name}
    if isinstance(expr, LiteralExpr):
        return set()
    if isinstance(expr, ArithmeticExpr):
        return expr_columns(expr.left) | expr_columns(expr.right)
    if isinstance(expr, MathExpr):
        return expr_columns(expr.operand)
    if isinstance(expr, (DatePartExpr, StringLengthExpr, BinningExpr)):
        return {expr.column}
    if isinstance(expr, DateDiffExpr):
        return {expr.start} | ({expr.end} if expr.end else set())
    if isinstance(expr, AggregateByExpr):
        return {expr.value_column, *expr.group_by}
    raise TypeError(f"unhandled expression node: {type(expr).__name__}")


def expr_is_stateful(expr: Expr) -> bool:
    """True if the expression learns anything from the data distribution."""
    if isinstance(expr, AggregateByExpr):
        return True
    if isinstance(expr, BinningExpr):
        return expr.quantiles is not None
    if isinstance(expr, ArithmeticExpr):
        return expr_is_stateful(expr.left) or expr_is_stateful(expr.right)
    if isinstance(expr, MathExpr):
        return expr_is_stateful(expr.operand)
    return False


# ───────────────────────────────────────────────────────────────────────────────
# Step base
# ───────────────────────────────────────────────────────────────────────────────


class BaseStep(BaseModel):
    """Fields common to every op.

    ``stage`` and ``stateful`` are :class:`ClassVar` — intrinsic properties of
    the operation, not user input. They are invisible to the JSON Schema the
    LLM sees, so the model cannot claim a row-filter is inference-safe.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    stage: ClassVar[Stage]
    stateful: ClassVar[bool]

    id: StepId = Field(description="Stable identifier. Enables UI reorder/undo and diffing.")
    enabled: bool = Field(default=True, description="Soft-disable without losing configuration.")
    source: StepSource = Field(default=StepSource.USER)
    reason: str | None = Field(
        default=None,
        max_length=500,
        description=(
            "Human-readable justification, shown verbatim in the UI. "
            "REQUIRED when source is 'ai' — an AI suggestion the user cannot "
            "evaluate is not a suggestion, it is an instruction."
        ),
    )

    @model_validator(mode="after")
    def _ai_steps_must_justify(self) -> BaseStep:
        if self.source == StepSource.AI and not (self.reason or "").strip():
            raise ValueError("steps with source='ai' must include a non-empty `reason`")
        return self

    def input_columns(self) -> set[str]:
        """Columns this step reads. Overridden per op."""
        return set()

    def output_columns(self) -> set[str]:
        """Columns this step creates. Empty means in-place."""
        return set()

    def removed_columns(self) -> set[str]:
        """Columns this step deletes."""
        return set()

    def is_stateful(self) -> bool:
        """Whether this *instance* needs a fit pass.

        Defaults to the class-level :attr:`stateful`. A few ops are stateful
        only under certain configurations (auto-detection modes, data-dependent
        expressions) and override this. The compiler calls this, never the
        ClassVar directly.
        """
        return self.stateful


# ───────────────────────────────────────────────────────────────────────────────
# RESHAPE ops — row-level, train-time only
# ───────────────────────────────────────────────────────────────────────────────


class DropRowsNaStep(BaseStep):
    """Drop rows with nulls in the given columns."""

    stage: ClassVar[Stage] = Stage.RESHAPE
    stateful: ClassVar[bool] = False

    op: Literal["drop_rows_na"] = "drop_rows_na"
    columns: list[ColumnName] | None = Field(
        default=None, description="None means consider all columns."
    )
    how: Literal["any", "all"] = "any"

    def input_columns(self) -> set[str]:
        return set(self.columns or [])


class DropDuplicatesStep(BaseStep):
    stage: ClassVar[Stage] = Stage.RESHAPE
    stateful: ClassVar[bool] = False

    op: Literal["drop_duplicates"] = "drop_duplicates"
    subset: list[ColumnName] | None = None
    keep: Literal["first", "last"] = "first"

    def input_columns(self) -> set[str]:
        return set(self.subset or [])


class FilterRowsStep(BaseStep):
    """Keep rows matching a condition.

    Note the absence of a query string. ``df.query("...")`` would be an
    injection surface; this is a typed predicate instead.
    """

    stage: ClassVar[Stage] = Stage.RESHAPE
    stateful: ClassVar[bool] = False

    op: Literal["filter_rows"] = "filter_rows"
    column: ColumnName
    comparison: ComparisonOp
    value: Scalar | list[Scalar] = None
    negate: bool = False

    @model_validator(mode="after")
    def _value_matches_comparison(self) -> FilterRowsStep:
        needs_list = self.comparison in (ComparisonOp.IN, ComparisonOp.NOT_IN)
        needs_none = self.comparison in (ComparisonOp.IS_NULL, ComparisonOp.NOT_NULL)

        if needs_list and not isinstance(self.value, list):
            raise ValueError(f"comparison '{self.comparison.value}' requires a list value")
        if needs_none and self.value is not None:
            raise ValueError(f"comparison '{self.comparison.value}' must not carry a value")
        if not needs_list and not needs_none:
            if self.value is None:
                raise ValueError(
                    f"comparison '{self.comparison.value}' requires a value "
                    "(use is_null/not_null to test for nulls)"
                )
            if isinstance(self.value, list):
                raise ValueError(f"comparison '{self.comparison.value}' requires a scalar value")
        return self

    def input_columns(self) -> set[str]:
        return {self.column}


# ───────────────────────────────────────────────────────────────────────────────
# TRANSFORM ops — column-level, compiled into the sklearn Pipeline
# ───────────────────────────────────────────────────────────────────────────────


class DropColumnsStep(BaseStep):
    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = False

    op: Literal["drop_columns"] = "drop_columns"
    columns: list[ColumnName] = Field(min_length=1)

    def input_columns(self) -> set[str]:
        return set(self.columns)

    def removed_columns(self) -> set[str]:
        return set(self.columns)


class RenameStep(BaseStep):
    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = False

    op: Literal["rename"] = "rename"
    mapping: dict[ColumnName, ColumnName] = Field(min_length=1)

    @field_validator("mapping")
    @classmethod
    def _no_collisions(cls, v: dict[str, str]) -> dict[str, str]:
        if len(set(v.values())) != len(v):
            raise ValueError("rename targets must be unique")
        return v

    def input_columns(self) -> set[str]:
        return set(self.mapping)

    def output_columns(self) -> set[str]:
        return set(self.mapping.values())

    def removed_columns(self) -> set[str]:
        return set(self.mapping)


class CoerceNumericStep(BaseStep):
    """Parse a messy string column into numbers.

    Handles the real-world cases the legacy heuristic was built for:
    ``"$1,200"``, ``"16GB"``, ``"45%"``, ``"1.2M"``.

    Stateful when ``strip_pattern`` is AUTO. The winning pattern is resolved
    once at fit time against the full training column and then **pinned**.
    Re-detecting at inference would be a correctness bug: a single-row
    prediction request carries nowhere near enough evidence to pick a pattern,
    so AUTO could resolve differently at serve time than it did at train time
    and silently feed the model values on a different scale.
    """

    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["coerce_numeric"] = "coerce_numeric"
    columns: list[ColumnName] = Field(min_length=1)
    strip_pattern: StripPattern = StripPattern.AUTO
    min_success_ratio: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description=(
            "Abort the coercion if fewer than this fraction of non-null values "
            "parse cleanly. Guards against mangling a genuinely categorical "
            "column into mostly-NaN. Default carried over from the legacy "
            "heuristic, which chose it empirically."
        ),
    )
    errors: Literal["coerce", "raise"] = "coerce"

    def is_stateful(self) -> bool:
        return self.strip_pattern == StripPattern.AUTO

    def input_columns(self) -> set[str]:
        return set(self.columns)


class CoerceDatetimeStep(BaseStep):
    """Parse strings into datetimes.

    Stateful when ``format`` is None: the inferred format is pinned at fit time
    for the same reason :class:`CoerceNumericStep` pins its strip pattern.
    Pandas infers per-call, so an ambiguous value like ``"03/04/2024"`` could
    be read as March 4th during training and April 3rd at inference.
    """

    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["coerce_datetime"] = "coerce_datetime"
    columns: list[ColumnName] = Field(min_length=1)
    format: str | None = Field(
        default=None, max_length=64, description="strptime format. None infers."
    )
    dayfirst: bool = False

    def is_stateful(self) -> bool:
        return self.format is None

    def input_columns(self) -> set[str]:
        return set(self.columns)


class ImputeStep(BaseStep):
    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["impute"] = "impute"
    columns: list[ColumnName] = Field(min_length=1)
    strategy: ImputeStrategy
    fill_value: Scalar = Field(default=None, description="Required when strategy='constant'.")
    add_indicator: bool = Field(
        default=False,
        description=(
            "Emit a companion `<col>_was_missing` flag. Missingness is often "
            "itself predictive; this makes that signal available instead of "
            "destroying it."
        ),
    )

    @model_validator(mode="after")
    def _constant_needs_value(self) -> ImputeStep:
        if self.strategy == ImputeStrategy.CONSTANT and self.fill_value is None:
            raise ValueError("strategy='constant' requires `fill_value`")
        if self.strategy != ImputeStrategy.CONSTANT and self.fill_value is not None:
            raise ValueError("`fill_value` is only valid with strategy='constant'")
        return self

    def input_columns(self) -> set[str]:
        return set(self.columns)

    def output_columns(self) -> set[str]:
        return {f"{c}_was_missing" for c in self.columns} if self.add_indicator else set()


class EncodeStep(BaseStep):
    """Categorical -> numeric, for every method except TARGET.

    Target encoding is deliberately a separate op (:class:`TargetEncodeStep`)
    because it has leakage semantics the others do not, and collapsing them
    into one op invites configuring it carelessly.
    """

    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["encode"] = "encode"
    columns: list[ColumnName] = Field(min_length=1)
    method: EncodeMethod = EncodeMethod.ONEHOT
    ordered_categories: list[str] | None = Field(
        default=None, description="Required for method='ordinal'; defines the ordering."
    )
    max_categories: int | None = Field(
        default=None,
        ge=2,
        le=1000,
        description="Cap one-hot width; rarer levels collapse into `__other__`.",
    )
    handle_unknown: Literal["ignore", "error"] = Field(
        default="ignore",
        description=(
            "Default 'ignore' so an unseen category at inference degrades "
            "gracefully rather than 500-ing a prediction request."
        ),
    )

    @model_validator(mode="after")
    def _validate_method(self) -> EncodeStep:
        if self.method == EncodeMethod.TARGET:
            raise ValueError("use the dedicated `target_encode` op for target encoding")
        if self.method == EncodeMethod.ORDINAL and not self.ordered_categories:
            raise ValueError(
                "method='ordinal' requires `ordered_categories` — otherwise the "
                "encoder invents an order that does not exist and the model "
                "learns a false ranking"
            )
        if self.ordered_categories and self.method != EncodeMethod.ORDINAL:
            raise ValueError("`ordered_categories` is only valid with method='ordinal'")
        if len(self.columns) > 1 and self.ordered_categories:
            raise ValueError("`ordered_categories` applies to a single column; split the step")
        return self

    def input_columns(self) -> set[str]:
        return set(self.columns)


class TargetEncodeStep(BaseStep):
    """Replace each category with a smoothed mean of the target.

    Separated from :class:`EncodeStep` because it is the single easiest way to
    leak. The compiler must fit this **inside** each CV fold using out-of-fold
    means. Fitting on the full training set produces a model that looks
    excellent in validation and fails in production.
    """

    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["target_encode"] = "target_encode"
    columns: list[ColumnName] = Field(min_length=1)
    smoothing: float = Field(
        default=10.0,
        ge=0.0,
        description=(
            "Blend weight toward the global mean. Higher values shrink rare "
            "categories harder, which is what stops a category with 2 rows "
            "from memorising its own target."
        ),
    )
    cv_folds: int = Field(
        default=5, ge=2, le=20, description="Folds used for out-of-fold mean computation."
    )

    def input_columns(self) -> set[str]:
        return set(self.columns)


class ScaleStep(BaseStep):
    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["scale"] = "scale"
    columns: list[ColumnName] = Field(min_length=1)
    method: ScaleMethod = ScaleMethod.STANDARD

    def input_columns(self) -> set[str]:
        return set(self.columns)


class ClipOutliersStep(BaseStep):
    """Winsorise rather than drop.

    Clipping is a TRANSFORM, not a RESHAPE, precisely because it must also
    apply at inference — otherwise an extreme input at serve time lands far
    outside the range the model ever saw during training.
    """

    stage: ClassVar[Stage] = Stage.TRANSFORM
    stateful: ClassVar[bool] = True

    op: Literal["clip_outliers"] = "clip_outliers"
    columns: list[ColumnName] = Field(min_length=1)
    method: OutlierMethod = OutlierMethod.IQR
    factor: float = Field(default=1.5, gt=0, description="IQR multiplier / z-score threshold.")
    lower_quantile: float = Field(default=0.01, ge=0.0, lt=1.0)
    upper_quantile: float = Field(default=0.99, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _quantiles_ordered(self) -> ClipOutliersStep:
        if self.lower_quantile >= self.upper_quantile:
            raise ValueError("`lower_quantile` must be strictly less than `upper_quantile`")
        return self

    def input_columns(self) -> set[str]:
        return set(self.columns)


class DeriveStep(BaseStep):
    """Create a new column from a typed expression tree. The Phase 7 surface."""

    stage: ClassVar[Stage] = Stage.TRANSFORM

    # Statefulness depends on the expression, so the ClassVar default is
    # conservative and `is_stateful()` below gives the precise answer.
    stateful: ClassVar[bool] = True

    op: Literal["derive"] = "derive"
    name: ColumnName = Field(description="Name of the new column.")
    expr: Expr
    drop_inputs: bool = Field(
        default=False, description="Remove the source columns after deriving."
    )

    def is_stateful(self) -> bool:
        return expr_is_stateful(self.expr)

    def input_columns(self) -> set[str]:
        return expr_columns(self.expr)

    def output_columns(self) -> set[str]:
        return {self.name}

    def removed_columns(self) -> set[str]:
        return self.input_columns() if self.drop_inputs else set()


# ───────────────────────────────────────────────────────────────────────────────
# The discriminated union
# ───────────────────────────────────────────────────────────────────────────────

RecipeStep = Annotated[
    Union[
        # RESHAPE
        DropRowsNaStep,
        DropDuplicatesStep,
        FilterRowsStep,
        # TRANSFORM
        DropColumnsStep,
        RenameStep,
        CoerceNumericStep,
        CoerceDatetimeStep,
        ImputeStep,
        EncodeStep,
        TargetEncodeStep,
        ScaleStep,
        ClipOutliersStep,
        DeriveStep,
    ],
    Field(discriminator="op"),
]


# ───────────────────────────────────────────────────────────────────────────────
# Validation reporting
# ───────────────────────────────────────────────────────────────────────────────


class ValidationIssue(BaseModel):
    """One problem found by :meth:`Recipe.validate_against_dataset`.

    Returned as data rather than raised, so the UI can render per-step markers
    and the LLM can be handed the issues for a repair round-trip.
    """

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    step_id: str | None
    message: str
    hint: str | None = None


class RecipeValidationError(ValueError):
    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = issues
        super().__init__("; ".join(f"[{i.severity}] {i.message}" for i in issues))


# ───────────────────────────────────────────────────────────────────────────────
# Recipe
# ───────────────────────────────────────────────────────────────────────────────


class Recipe(BaseModel):
    """An ordered, replayable list of cleaning + feature steps.

    Stored as JSON on ``Dataset.recipe``. Typically 1-3 KB — compare with the
    legacy approach of serialising the whole DataFrame into a ``TextField``,
    which is why the old SQLite file reached 39 MB holding 92 rows.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    steps: list[RecipeStep] = Field(default_factory=list, max_length=MAX_STEPS)

    # ── partitions ────────────────────────────────────────────────────────────

    @property
    def active_steps(self) -> list[RecipeStep]:
        return [s for s in self.steps if s.enabled]

    @property
    def reshape_steps(self) -> list[RecipeStep]:
        """Train-time only. Applied to the DataFrame before the split."""
        return [s for s in self.active_steps if s.stage is Stage.RESHAPE]

    @property
    def transform_steps(self) -> list[RecipeStep]:
        """Compiled into the sklearn Pipeline. Runs at train AND inference."""
        return [s for s in self.active_steps if s.stage is Stage.TRANSFORM]

    @property
    def pending_ai_steps(self) -> list[RecipeStep]:
        """AI proposals awaiting human accept/reject. Rendered as a diff."""
        return [s for s in self.steps if s.source == StepSource.AI and not s.enabled]

    # ── introspection ─────────────────────────────────────────────────────────

    def referenced_columns(self) -> set[str]:
        out: set[str] = set()
        for s in self.active_steps:
            out |= s.input_columns()
        return out

    def resulting_columns(self, initial: set[str]) -> set[str]:
        """Simulate the schema after applying the recipe.

        Lets the UI preview the output shape and lets validation catch a step
        that references a column an earlier step already dropped — without
        touching any data.
        """
        cols = set(initial)
        for s in self.active_steps:
            cols -= s.removed_columns()
            cols |= s.output_columns()
        return cols

    def fingerprint(self) -> str:
        """Stable content hash. Keys the profile/LLM/artifact caches.

        Only semantically meaningful content participates — ``reason`` and
        ``source`` are excluded so re-wording an explanation does not
        invalidate a cached training run.
        """
        payload = [
            {k: v for k, v in s.model_dump(mode="json").items() if k not in ("reason", "source")}
            for s in self.active_steps
        ]
        blob = json.dumps(
            {"schema_version": self.schema_version, "steps": payload},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    # ── structural validation (no dataset required) ───────────────────────────

    @model_validator(mode="after")
    def _unique_step_ids(self) -> Recipe:
        seen: set[str] = set()
        for s in self.steps:
            if s.id in seen:
                raise ValueError(f"duplicate step id: {s.id!r}")
            seen.add(s.id)
        return self

    # ── contextual validation (dataset-aware guardrails) ──────────────────────

    def validate_against_dataset(
        self,
        *,
        columns: list[str],
        target_column: str | None = None,
        strict: bool = False,
    ) -> list[ValidationIssue]:
        """Check the recipe against a concrete dataset schema.

        This is the guardrail layer that makes LLM-authored recipes safe to
        show a user. It runs **before** anything is displayed, so a malformed
        suggestion never reaches the UI.

        Args:
            columns: Column names present in the source dataset.
            target_column: Prediction target, if already chosen.
            strict: Raise :class:`RecipeValidationError` instead of returning.

        Returns:
            Issues found, empty if clean. Warnings do not block execution.
        """
        issues: list[ValidationIssue] = []
        available = set(columns)
        initial_count = len(available)

        # Walk the steps, tracking the evolving schema so we catch
        # use-after-drop rather than only checking against the initial columns.
        for step in self.active_steps:
            missing = step.input_columns() - available
            if missing:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        step_id=step.id,
                        message=(
                            f"step '{step.id}' ({step.op}) references unknown "
                            f"column(s): {sorted(missing)}"
                        ),
                        hint="Column is absent from the dataset or was dropped by an earlier step.",
                    )
                )

            collisions = step.output_columns() & available
            if collisions:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        step_id=step.id,
                        message=f"step '{step.id}' overwrites existing column(s): {sorted(collisions)}",
                    )
                )

            if target_column:
                if target_column in step.removed_columns():
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            step_id=step.id,
                            message=f"step '{step.id}' drops the target column '{target_column}'",
                            hint="The target must survive the recipe.",
                        )
                    )
                # Leakage: a derived feature built from the target trivially
                # predicts it. This is the single most common way a beginner
                # gets 0.99 accuracy and a useless model.
                if isinstance(step, DeriveStep) and target_column in step.input_columns():
                    issues.append(
                        ValidationIssue(
                            severity="error",
                            step_id=step.id,
                            message=(
                                f"step '{step.id}' derives '{step.name}' from the "
                                f"target column '{target_column}' — this leaks the "
                                "answer into the features"
                            ),
                            hint="Scores will look excellent and the model will fail in production.",
                        )
                    )
                if target_column in step.input_columns() and isinstance(
                    step, (ScaleStep, EncodeStep, ClipOutliersStep)
                ):
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            step_id=step.id,
                            message=f"step '{step.id}' transforms the target column '{target_column}'",
                            hint="Target transforms are handled by the training engine, not the recipe.",
                        )
                    )

            available -= step.removed_columns()
            available |= step.output_columns()

        # Bulk-destruction guard — primarily aimed at runaway AI suggestions.
        dropped = initial_count - len(available & set(columns))
        if initial_count and dropped / initial_count > MAX_DROP_COLUMN_RATIO:
            issues.append(
                ValidationIssue(
                    severity="error",
                    step_id=None,
                    message=(
                        f"recipe drops {dropped}/{initial_count} columns "
                        f"(>{MAX_DROP_COLUMN_RATIO:.0%} of the dataset)"
                    ),
                    hint="Likely an over-eager suggestion. Review before applying.",
                )
            )

        if not available:
            issues.append(
                ValidationIssue(
                    severity="error",
                    step_id=None,
                    message="recipe removes every column",
                )
            )

        if strict and any(i.severity == "error" for i in issues):
            raise RecipeValidationError([i for i in issues if i.severity == "error"])

        return issues

    # ── LLM interface ─────────────────────────────────────────────────────────

    @classmethod
    def llm_tool_schema(cls) -> dict:
        """JSON Schema handed to the LLM as a tool-call definition.

        Because every model sets ``extra="forbid"`` and ``op`` is a
        discriminated literal, the model physically cannot emit an operation
        outside this allowlist — malformed output fails validation at the
        boundary rather than reaching pandas.
        """
        return cls.model_json_schema(mode="serialization")


# Resolve forward references declared under `from __future__ import annotations`.
Recipe.model_rebuild()
