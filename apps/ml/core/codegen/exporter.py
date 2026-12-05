"""Deterministic code & notebook generator from a Kortex Recipe + trained model."""

from __future__ import annotations

import base64
import json
import pprint
import re
import zlib
from pathlib import Path
from typing import Any

from core.recipe.schema import Recipe


def _artifact_filename(model_name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name) or "model"
    return f"{safe}.joblib"


def _recipe_archive_b64() -> str:
    recipe_dir = Path(__file__).resolve().parents[1] / "recipe"
    files = {
        name: (recipe_dir / name).read_text(encoding="utf-8")
        for name in ("__init__.py", "schema.py", "ops.py", "compiler.py")
    }
    raw = json.dumps(files, separators=(",", ":")).encode("utf-8")
    return base64.b64encode(zlib.compress(raw, level=9)).decode("ascii")


def _core_shim_block(include_full_recipe: bool) -> str:
    if include_full_recipe:
        archive = _recipe_archive_b64()
        return f'''def _install_core_shim() -> None:
    """Provide ``core.recipe.*`` in-memory when running outside the Kortex repo."""
    import base64
    import importlib.abc
    import importlib.util
    import json
    import sys
    import types
    import zlib

    if importlib.util.find_spec("core") is not None:
        return

    files = json.loads(zlib.decompress(base64.b64decode({archive!r})).decode("utf-8"))
    module_map = {{
        "core": ("", True),
        "core.recipe": (files["__init__.py"], True),
        "core.recipe.schema": (files["schema.py"], False),
        "core.recipe.ops": (files["ops.py"], False),
        "core.recipe.compiler": (files["compiler.py"], False),
    }}

    class _Loader(importlib.abc.Loader):
        def __init__(self, source: str, is_pkg: bool) -> None:
            self._source = source
            self._is_pkg = is_pkg

        def create_module(self, spec):
            mod = types.ModuleType(spec.name)
            if self._is_pkg:
                mod.__path__ = []
            return mod

        def exec_module(self, mod) -> None:
            if self._source:
                exec(compile(self._source, mod.__name__, "exec"), mod.__dict__)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            entry = module_map.get(fullname)
            if entry is None:
                return None
            source, is_pkg = entry
            return importlib.util.spec_from_loader(
                fullname, _Loader(source, is_pkg), is_package=is_pkg
            )

    sys.meta_path.insert(0, _Finder())
'''

    return '''def _install_core_shim() -> None:
    """Provide ``core.recipe.compiler.AlignColumns`` when running standalone."""
    import importlib.util
    import sys
    import types
    import numpy as np
    from sklearn.base import BaseEstimator, TransformerMixin

    if importlib.util.find_spec("core") is not None:
        return

    class AlignColumns(BaseEstimator, TransformerMixin):
        def __init__(self, fill_value: float = 0.0) -> None:
            self.fill_value = fill_value

        def _numify(self, X: pd.DataFrame):
            out = X.copy()
            unconverted = []
            for col in out.columns:
                s = out[col]
                if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                    continue
                if pd.api.types.is_bool_dtype(s):
                    out[col] = s.astype("int8")
                elif pd.api.types.is_datetime64_any_dtype(s):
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

    core_mod = types.ModuleType("core")
    core_mod.__path__ = []
    recipe_mod = types.ModuleType("core.recipe")
    recipe_mod.__path__ = []
    compiler_mod = types.ModuleType("core.recipe.compiler")
    compiler_mod.AlignColumns = AlignColumns
    recipe_mod.compiler = compiler_mod
    core_mod.recipe = recipe_mod
    sys.modules["core"] = core_mod
    sys.modules["core.recipe"] = recipe_mod
    sys.modules["core.recipe.compiler"] = compiler_mod
'''


def generate_predict_script(
    recipe: Recipe,
    *,
    model_name: str,
    target_column: str,
    feature_names: list[str],
    problem_type: str,
) -> str:
    """Generate a standalone, runnable ``predict.py`` inference script."""
    recipe_repr = pprint.pformat(recipe.model_dump(mode="json"), indent=2, sort_dicts=False)
    features_repr = repr(feature_names)
    model_filename = _artifact_filename(model_name)
    shim = _core_shim_block(bool(recipe.transform_steps))
    return f'''"""Kortex inference script — {model_name} ({problem_type}) for target '{target_column}'.

Usage:
    python predict.py input.csv predictions.csv
"""

from __future__ import annotations

import sys
import joblib
import pandas as pd

TARGET_COLUMN = {target_column!r}
FEATURE_NAMES = {features_repr}

RECIPE_SPEC = {recipe_repr}


{shim}
def predict_dataframe(df: pd.DataFrame, model_path: str = {model_filename!r}) -> pd.DataFrame:
    _install_core_shim()
    pipeline = joblib.load(model_path)
    missing = [c for c in FEATURE_NAMES if c not in df.columns]
    for col in missing:
        df[col] = None
    X = df[FEATURE_NAMES]
    preds = pipeline.predict(X)
    out = df.copy()
    out[f"{{TARGET_COLUMN}}_pred"] = preds
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X)
            out["confidence"] = probs.max(axis=1)
        except Exception:
            pass
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <input.csv> [output.csv]")
        sys.exit(1)
    inp = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    frame = pd.read_csv(inp)
    result = predict_dataframe(frame)
    result.to_csv(out_path, index=False)
    print(f"Wrote {{len(result)}} predictions to {{out_path}}")
'''


def _md_cell(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def _code_cell(code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def generate_notebook(
    recipe: Recipe,
    *,
    model_name: str,
    target_column: str,
    feature_names: list[str],
    problem_type: str,
) -> dict[str, Any]:
    """Generate a documented nbformat v4 Jupyter notebook reproducing the pipeline."""
    steps_summary = "\n".join(
        f"- `{s.id}` (`{s.op}`)" + (f" — {s.reason}" if s.reason else "")
        for s in recipe.active_steps
    ) or "- *(no recipe steps)*"

    model_filename = _artifact_filename(model_name)
    cells = [
        _md_cell(
            f"# Kortex Exported Pipeline — `{model_name}`\n\n"
            f"- **Problem type:** `{problem_type}`\n"
            f"- **Target column:** `{target_column}`\n"
            f"- **Input features ({len(feature_names)}):** `{feature_names}`\n\n"
            f"## Recipe Steps\n{steps_summary}"
        ),
        _code_cell(
            "import json\nimport joblib\nimport pandas as pd\n\n"
            f"TARGET_COLUMN = {target_column!r}\n"
            f"FEATURE_NAMES = {feature_names!r}\n"
            f"RECIPE = {json.dumps(recipe.model_dump(mode='json'), indent=2)}"
        ),
        _md_cell("## Load Saved Pipeline & Score New Data"),
        _code_cell(
            f"pipeline = joblib.load({model_filename!r})\n"
            "# df = pd.read_csv('your_data.csv')\n"
            "# preds = pipeline.predict(df[FEATURE_NAMES])\n"
            "# print(preds[:5])"
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "cells": cells,
    }


def generate_export_bundle(
    recipe: Recipe,
    *,
    model_name: str,
    target_column: str,
    feature_names: list[str],
    problem_type: str,
) -> dict[str, str]:
    """Return a runnable export bundle mapping filename -> file contents."""
    nb = generate_notebook(
        recipe,
        model_name=model_name,
        target_column=target_column,
        feature_names=feature_names,
        problem_type=problem_type,
    )
    script = generate_predict_script(
        recipe,
        model_name=model_name,
        target_column=target_column,
        feature_names=feature_names,
        problem_type=problem_type,
    )
    req_lines = ["joblib>=1.3", "numpy>=2.0", "pandas>=2.2", "scikit-learn>=1.5"]
    if recipe.transform_steps:
        req_lines.append("pydantic>=2.0")
    if model_name.lower() == "lightgbm":
        req_lines.append("lightgbm>=4.0")
    elif model_name.lower() == "xgboost":
        req_lines.append("xgboost>=2.0")
    reqs = "\n".join(req_lines) + "\n"
    readme = (
        f"# Kortex Model Bundle — {model_name}\n\n"
        f"Trained for `{target_column}` ({problem_type}).\n\n"
        "## Quickstart\n```bash\npip install -r requirements.txt\n"
        "python predict.py input.csv predictions.csv\n```\n"
    )
    model_filename = _artifact_filename(model_name)
    dockerfile = (
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "COPY requirements.txt .\n"
        "RUN pip install --no-cache-dir -r requirements.txt\n"
        f"COPY predict.py {model_filename} ./\n"
        'ENTRYPOINT ["python", "predict.py"]\n'
    )
    return {
        "predict.py": script,
        "pipeline.ipynb": json.dumps(nb, indent=2),
        "requirements.txt": reqs,
        "README.md": readme,
        "Dockerfile": dockerfile,
    }
