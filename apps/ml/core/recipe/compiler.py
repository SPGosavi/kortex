"""Recipe -> sklearn Pipeline.

The bridge between the declarative recipe (``schema.py``), the pandas
executors (``ops.py``), and the ML stack.

---------------------------------------------------------------------------
Why a Pipeline of steps, not one ColumnTransformer
---------------------------------------------------------------------------

The obvious compile target is ``ColumnTransformer``, and it is wrong here.
``ColumnTransformer`` applies its transformers **in parallel** to disjoint
column subsets. Recipes are **sequential** and frequently chain several ops
over the same column::

    coerce_numeric(price) -> impute(price) -> clip_outliers(price) -> scale(price)

Expressed as a ColumnTransformer, those four would each receive the original
raw ``price`` and fight over the output. So each recipe step compiles into its
own DataFrame-in / DataFrame-out transformer, and they are composed with
``Pipeline``, which *is* sequential.

The legacy code sidestepped this by mutating a DataFrame in a Django view and
then — fatally — training on the original unmutated file. Compiling to a real
sklearn Pipeline is what makes train and inference share one code path by
construction rather than by discipline.

---------------------------------------------------------------------------
Leakage guarantees this module is responsible for
---------------------------------------------------------------------------

1. **Every stateful op is fit inside the Pipeline.** Passing the compiled
   pipeline to ``cross_val_score`` therefore refits imputation means, encoder
   vocabularies, and scaler variances on each training fold. Fitting them once
   on the full dataset — which is what almost every tutorial does — leaks
   validation-fold statistics into training.

2. **Target encoding emits out-of-fold values during ``fit_transform``.** See
   :class:`TargetEncodeTransformer`. Using in-fold means would let a category
   memorise its own target.

3. **Inference columns are realigned to the training schema.** See
   :class:`AlignColumns`. Without it, a one-hot column absent from a prediction
   request shifts every downstream feature by one position and the model
   silently scores garbage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from core.recipe import ops
from core.recipe.schema import Recipe, Stage, TargetEncodeStep

__all__ = [
    "AlignColumns",
    "StepTransformer",
    "TargetEncodeTransformer",
    "compile_recipe",
    "find_step",
    "prepare_training_frame",
]


# ═══════════════════════════════════════════════════════════════════════════════
# Per-step transformer
# ═══════════════════════════════════════════════════════════════════════════════


class StepTransformer(BaseEstimator, TransformerMixin):
    """Wraps one TRANSFORM recipe step as an sklearn transformer.

    DataFrame in, DataFrame out — so steps compose readably and intermediate
    results stay inspectable in a debugger, which matters a great deal when
    you are explaining the pipeline to a student in Learn Mode.
    """

    def __init__(self, step):
        self.step = step

    def fit(self, X: pd.DataFrame, y=None):
        self.state_ = ops.fit_step(X, self.step, y=y)
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return ops.transform_step(X, self.step, getattr(self, "state_", {}))

    def __repr__(self) -> str:  # nicer pipeline printout
        return f"StepTransformer({self.step.op}:{self.step.id})"


class TargetEncodeTransformer(StepTransformer):
    """Target encoding with out-of-fold values on the training pass.

    ``fit_transform`` (what ``Pipeline.fit`` calls) returns **out-of-fold**
    encodings: each row is encoded using a mapping learned from the folds it
    was *not* part of. ``transform`` (what ``Pipeline.predict`` calls) uses the
    full-data mapping.

    That asymmetry is the entire point. Encoding training rows with a mapping
    that saw their own targets is the classic way to produce a model with a
    spectacular validation score and no predictive power whatsoever.
    """

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params) -> pd.DataFrame:
        if y is None:
            raise ValueError(
                f"step '{self.step.id}': target encoding requires y at fit time"
            )
        self.fit(X, y)

        y_ser = pd.Series(y).reset_index(drop=True)
        X_reset = X.reset_index(drop=True)
        out = X_reset.copy()

        n_splits = min(self.step.cv_folds, max(2, len(X_reset) // 2))
        stratify = y_ser.nunique(dropna=True) <= max(2, int(np.sqrt(len(y_ser))))
        splitter = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            if stratify
            else KFold(n_splits=n_splits, shuffle=True, random_state=42)
        )
        split_args = (X_reset, y_ser) if stratify else (X_reset,)

        for col in self.step.columns:
            if col not in out.columns:
                continue
            oof = pd.Series(np.nan, index=X_reset.index, dtype="float64")
            for train_idx, val_idx in splitter.split(*split_args):
                fold_step = self.step.model_copy(update={"columns": [col]})
                fold_state = ops.fit_step(
                    X_reset.iloc[train_idx], fold_step, y=y_ser.iloc[train_idx]
                )
                encoded = ops.transform_step(
                    X_reset.iloc[val_idx], fold_step, fold_state
                )[col]
                oof.iloc[val_idx] = pd.to_numeric(encoded, errors="coerce").to_numpy()
            # Rows in no validation fold (shouldn't happen) fall back to the prior.
            out[col] = oof.fillna(self.state_.get("prior", 0.0))

        out.index = X.index
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# Finalisation
# ═══════════════════════════════════════════════════════════════════════════════


class AlignColumns(BaseEstimator, TransformerMixin):
    """Pin the post-recipe feature schema and enforce it at inference.

    Three jobs, all of them about train/serve consistency:

    * **Expand datetimes.** A raw datetime column cannot feed an sklearn
      estimator. Any that survive the recipe are converted to epoch seconds
      rather than silently dropped, so the information is not lost.
    * **Coerce to numeric.** Anything still non-numeric after the recipe
      becomes NaN-filled numeric. If this fires often it means the recipe is
      incomplete, which :attr:`unconverted_` records for the UI to surface.
    * **Reindex to the training schema.** Missing columns are added as 0,
      unexpected columns dropped, and the order restored. This is the bug that
      bites in production: a prediction request lacking one one-hot level
      shifts every subsequent feature and the model scores nonsense while
      returning a perfectly confident number.
    """

    def __init__(self, fill_value: float = 0.0):
        self.fill_value = fill_value

    def _numify(self, X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        out = X.copy()
        unconverted: list[str] = []
        for col in out.columns:
            s = out[col]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                continue
            if pd.api.types.is_bool_dtype(s):
                out[col] = s.astype("int8")
            elif pd.api.types.is_datetime64_any_dtype(s):
                # Epoch seconds. Subtraction (rather than astype) keeps NaT as
                # NaN instead of turning it into a huge negative integer.
                out[col] = (s - pd.Timestamp("1970-01-01")).dt.total_seconds()
            else:
                coerced = pd.to_numeric(s, errors="coerce")
                if coerced.notna().sum() == 0 and s.notna().sum() > 0:
                    unconverted.append(str(col))
                out[col] = coerced
        return out, unconverted

    def fit(self, X: pd.DataFrame, y=None):
        numeric, unconverted = self._numify(X)
        self.feature_names_out_ = list(numeric.columns)
        self.unconverted_ = unconverted
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        numeric, _ = self._numify(X)
        aligned = numeric.reindex(columns=self.feature_names_out_)
        return aligned.fillna(self.fill_value).astype("float64")

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_, dtype=object)


# ═══════════════════════════════════════════════════════════════════════════════
# Compilation
# ═══════════════════════════════════════════════════════════════════════════════


def _step_name(index: int, step) -> str:
    """Pipeline step name.

    sklearn reserves ``__`` as its parameter-routing separator and rejects any
    estimator name containing it, so ``-`` is used to join the parts and any
    accidental ``__`` (a step id may legally start with an underscore) is
    collapsed. The index prefix keeps names unique and makes the printed
    pipeline read in execution order.
    """
    return f"{index:02d}-{step.op}-{step.id}".replace("__", "_")


def compile_recipe(recipe: Recipe, *, align: bool = True) -> Pipeline:
    """Compile the TRANSFORM steps of a recipe into an sklearn Pipeline.

    RESHAPE steps are deliberately excluded — they change the row set and are
    meaningless at inference. Apply them with
    :func:`prepare_training_frame` before fitting.

    Args:
        recipe: The recipe to compile.
        align: Append :class:`AlignColumns` to guarantee numeric, correctly
            ordered output. Disable only to inspect intermediate DataFrames.

    Returns:
        A Pipeline safe to hand to ``cross_val_score`` — every stateful op
        refits per fold.
    """
    steps: list[tuple[str, BaseEstimator]] = []
    for i, step in enumerate(recipe.transform_steps):
        if step.stage is not Stage.TRANSFORM:
            continue
        cls = TargetEncodeTransformer if isinstance(step, TargetEncodeStep) else StepTransformer
        steps.append((_step_name(i, step), cls(step)))

    if align:
        steps.append(("align", AlignColumns()))

    if not steps:
        steps = [("align", AlignColumns())]

    return Pipeline(steps)


def find_step(pipeline: Pipeline, step_id: str):
    """Look up a fitted transformer by its recipe step id.

    Pipeline step names carry an index prefix, so callers should not construct
    them by hand.
    """
    for _name, transformer in pipeline.steps:
        if getattr(getattr(transformer, "step", None), "id", None) == step_id:
            return transformer
    raise KeyError(f"no step with id {step_id!r} in pipeline")


def prepare_training_frame(
    df: pd.DataFrame, recipe: Recipe, target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply RESHAPE steps and split off the target.

    Call this once, before fitting. The returned ``X`` still contains raw
    columns — the TRANSFORM steps run inside the compiled pipeline so they are
    refit per CV fold.

    Raises:
        KeyError: If the target column does not survive the reshape steps.
    """
    reshaped = ops.apply_reshape_steps(df, recipe)
    if target_column not in reshaped.columns:
        raise KeyError(
            f"target column '{target_column}' is not present after reshape steps; "
            f"available: {sorted(reshaped.columns)[:15]}"
        )
    y = reshaped[target_column]
    X = reshaped.drop(columns=[target_column])
    return X, y
