"""Tests for core.profiling, core.leakage, core.automl.explain, and core.ingestion."""

import numpy as np
import pandas as pd

from core.automl import AutoMLEngine
from core.automl.explain import explain_model
from core.ingestion import load_csv_bytes
from core.leakage import detect_leakage
from core.profiling import profile_dataframe


def test_profile_dataframe_detects_semantic_types():
    n = 30
    df = pd.DataFrame(
        {
            "user_id": [f"U{i:04d}" for i in range(n)],
            "price": [f"${10 + i}.00" for i in range(n)],
            "is_active": [True, False] * (n // 2),
            "region": ["North", "South", "East"] * (n // 3),
            "score": np.linspace(0.0, 100.0, n),
        }
    )
    prof = profile_dataframe(df)
    by_name = {c.name: c for c in prof.columns}
    assert prof.row_count == 30
    assert prof.column_count == 5
    assert by_name["user_id"].semantic_type == "id"
    assert by_name["price"].semantic_type == "currency"
    assert by_name["is_active"].semantic_type == "boolean"
    assert by_name["region"].semantic_type == "categorical"
    assert by_name["score"].semantic_type == "numeric"
    assert by_name["score"].numeric_summary is not None


def test_detect_leakage_flags_id_constant_and_perfect_predictor():
    n = 60
    target = [0, 1] * (n // 2)
    df = pd.DataFrame(
        {
            "row_id": [f"ID_{i}" for i in range(n)],
            "const_col": ["same"] * n,
            "leaky_col": [t * 100 for t in target],
            "noise": np.random.default_rng(1).normal(size=n),
            "target": target,
        }
    )
    warnings = detect_leakage(df, target_column="target")
    kinds = {(w.column, w.kind) for w in warnings}
    assert ("row_id", "identifier") in kinds
    assert ("const_col", "constant") in kinds
    assert ("leaky_col", "perfect_predictor") in kinds
    assert all(w.column != "noise" for w in warnings)


def test_explain_model_returns_sorted_importances():
    rng = np.random.default_rng(42)
    n = 100
    x_signal = rng.normal(0, 1, n)
    x_noise = rng.normal(0, 1, n)
    y = (x_signal > 0).astype(int)
    df = pd.DataFrame({"signal": x_signal, "noise": x_noise, "target": y})

    engine = AutoMLEngine(target_column="target", cv_folds=3, time_budget_sec=0.01)
    res = engine.train(df)
    pipe = engine.trained_models[res.recommended_model]
    imps = explain_model(pipe, df[["signal", "noise"]], engine.target_encoder.transform(df["target"].astype(str)), problem_type="classification")
    assert imps[0].feature == "signal"
    assert imps[0].importance > imps[1].importance


def test_load_csv_bytes_sniffs_semicolon_and_bom():
    raw = "\ufeffa;b;c\n1;2;3\n4;5;6\n".encode("utf-8")
    df = load_csv_bytes(raw)
    assert list(df.columns) == ["a", "b", "c"]
    assert len(df) == 2
