from __future__ import annotations

import numpy as np
import pandas as pd

from core.profiler import profile_dataset
from core.stats import association, cramers_v, is_id_like
from tests.conftest import SAMPLES


def test_profile_messy_churn():
    df = pd.read_csv(SAMPLES / "synthetic_churn_messy.csv")
    p = profile_dataset(df)
    assert p.n_rows == 1025 and p.n_duplicate_rows >= 25
    assert p.column("customer_id").semantic == "id"
    assert p.column("monthly_charges").numeric_as_text
    assert p.column("signup_date").semantic == "datetime"
    assert p.column("signup_date").date_ambiguity == "dayfirst"
    assert p.column("support_calls").sentinels.get("-999") == 15
    assert p.column("region").sentinels.get("unknown") == 15
    assert p.column("tenure_months").n_missing >= 30
    assert "churn" in p.potential_targets
    assert "customer_id" in p.potential_leakage
    assert "churn_reason_code" in p.potential_leakage


def test_edge_frames():
    p = profile_dataset(pd.DataFrame({"a": [np.nan, np.nan], "b": [1, 1]}))
    assert p.column("a").semantic == "empty"
    assert p.column("b").is_constant
    p1 = profile_dataset(pd.DataFrame({"a": [1.0]}))
    assert p1.n_rows == 1 and p1.warnings
    p0 = profile_dataset(pd.DataFrame({"a": pd.Series([], dtype=float)}))
    assert p0.n_rows == 0 and p0.columns[0].semantic == "empty"


def test_flags():
    n = 200
    df = pd.DataFrame(
        {
            "age": [25] * (n - 3) + [-5, -1, 30],
            "near": ["x"] * 196 + ["y"] * 4,
            "mixed": ["1", "2", "a", "b"] * 50,
            "amb": ["01/02/2020", "03/04/2021"] * 100,
            "hi": [f"cat{i}" for i in range(150)] + ["cat0"] * 50,
            "pct": ["10%", "20%"] * 100,
        }
    )
    p = profile_dataset(df)
    assert p.column("age").impossible_negatives == 2
    assert p.column("near").is_near_constant
    assert p.column("mixed").is_mixed_type
    assert p.column("amb").date_ambiguity == "ambiguous"
    assert p.column("hi").is_high_cardinality
    assert p.column("pct").numeric_as_text
    assert p.column("age").stats["min"] == -5


def test_stats_helpers():
    assert is_id_like(pd.Series(range(1, 101)), "row")
    assert is_id_like(pd.Series([f"u{i}" for i in range(50)]), "user_id")
    assert not is_id_like(pd.Series(np.random.default_rng(0).normal(size=50)), "x")
    a = pd.Series(["a", "b"] * 50)
    assert abs(cramers_v(a, a) - 1) < 1e-9
    assert abs(association(pd.Series(range(50)), pd.Series(range(50)) * 2, True) - 1.0) < 1e-9
