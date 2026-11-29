"""Deterministic code & notebook generator from a Kortex Recipe + trained model."""

from __future__ import annotations

import json
from typing import Any

from core.recipe.schema import Recipe


def generate_predict_script(
    recipe: Recipe,
    *,
    model_name: str,
    target_column: str,
    feature_names: list[str],
    problem_type: str,
) -> str:
    """Generate a standalone, runnable ``predict.py`` inference script."""
    recipe_json = json.dumps(recipe.model_dump(mode="json"), indent=2)
    features_repr = repr(feature_names)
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

RECIPE_SPEC = {recipe_json}


def predict_dataframe(df: pd.DataFrame, model_path: str = "model.pkl") -> pd.DataFrame:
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
            "pipeline = joblib.load('model.pkl')\n"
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
    reqs = "joblib>=1.3\nnumpy>=2.0\npandas>=2.2\nscikit-learn>=1.5\n"
    readme = (
        f"# Kortex Model Bundle — {model_name}\n\n"
        f"Trained for `{target_column}` ({problem_type}).\n\n"
        "## Quickstart\n```bash\npip install -r requirements.txt\n"
        "python predict.py input.csv predictions.csv\n```\n"
    )
    dockerfile = (
        "FROM python:3.12-slim\n"
        "WORKDIR /app\n"
        "COPY requirements.txt .\n"
        "RUN pip install --no-cache-dir -r requirements.txt\n"
        "COPY predict.py model.pkl ./\n"
        'ENTRYPOINT ["python", "predict.py"]\n'
    )
    return {
        "predict.py": script,
        "pipeline.ipynb": json.dumps(nb, indent=2),
        "requirements.txt": reqs,
        "README.md": readme,
        "Dockerfile": dockerfile,
    }
