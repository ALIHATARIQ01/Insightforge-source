from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin

from engines import automl as A
from engines.automl import (
    AutoMLConfig,
    FrequencyEncoder,
    classification_metrics,
    leakage_guard,
    regression_metrics,
    run_automl,
    validate_target,
)
from tests.conftest import SAMPLES


def _clf_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y = (x1 + 0.5 * x2 + rng.normal(0, 0.5, n) > 0).astype(int)
    return pd.DataFrame(
        {"row_id": np.arange(n), "x1": x1, "x2": x2, "cat": rng.choice(["a", "b", "c"], n), "y": y}
    )


def test_target_validation():
    assert not validate_target(pd.DataFrame({"y": [1] * 50, "x": range(50)}), "y").ok
    assert not validate_target(pd.DataFrame({"y": [0, 1] * 5, "x": range(10)}), "y").ok  # too few rows
    many = pd.DataFrame({"y": [f"c{i}" for i in range(100)] * 2, "x": range(200)})
    assert not validate_target(many, "y", "classification").ok
    imb = pd.DataFrame({"y": [0] * 190 + [1] * 10, "x": range(200)})
    c = validate_target(imb, "y")
    assert c.ok and c.imbalanced
    sk = pd.DataFrame({"y": np.exp(np.random.default_rng(0).normal(size=200) * 1.5), "x": range(200)})
    assert validate_target(sk, "y").offer_log_transform
    miss = pd.DataFrame({"y": [0, 1, None] * 20, "d": pd.date_range("2020", periods=60), "x": range(60)})
    c = validate_target(miss, "y")
    assert c.n_missing_target == 20 and c.datetime_columns == ["d"]
    assert not validate_target(pd.DataFrame({"y": pd.date_range("2020", periods=40)}), "y").ok


def test_leakage_guard_catches_injected_columns():
    df = _clf_df()
    df["leak_copy"] = df["y"] * 2 + 1  # deterministic function of the target
    df["label_text"] = df["y"].map({0: "stay", 1: "leave"})
    df["noisy_ok"] = df["x1"] + np.random.default_rng(1).normal(0, 3, len(df))
    flags = {f.column: f.reason for f in leakage_guard(df, "y", "classification")}
    assert "row_id" in flags and "ID-like" in flags["row_id"]
    assert "leak_copy" in flags and "label_text" in flags
    assert "x1" not in flags and "noisy_ok" not in flags and "cat" not in flags
    reg = pd.DataFrame(
        {"t": np.arange(100.0) ** 1.5, "f": np.arange(100.0), "z": np.random.default_rng(0).normal(size=100)}
    )
    rf = {f.column for f in leakage_guard(reg, "t", "regression")}
    assert "f" in rf and "z" not in rf


def test_metrics_match_hand_computed():
    y = np.array(["0", "0", "1", "1", "1"])
    p = np.array(["0", "1", "1", "1", "0"])
    m = classification_metrics(y, p, None, np.array(["0", "1"]), "1")
    # TP=2 FP=1 FN=1 -> precision 2/3, recall 2/3, F1 2/3, accuracy 3/5
    assert m["accuracy"] == pytest.approx(0.6)
    assert (
        m["precision"] == pytest.approx(2 / 3)
        and m["recall"] == pytest.approx(2 / 3)
        and m["f1"] == pytest.approx(2 / 3)
    )
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]])
    m = classification_metrics(y, p, proba, np.array(["0", "1"]), "1")
    # positives scores 0.8,0.7,0.4 vs negatives 0.1,0.6 -> pairs won: (0.8>0.1,0.8>0.6,0.7>0.1,0.7>0.6,0.4>0.1) = 5/6
    assert m["roc_auc"] == pytest.approx(5 / 6)
    r = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0]))
    assert (
        r["mae"] == pytest.approx(1.0)
        and r["mse"] == pytest.approx(5 / 3)
        and r["rmse"] == pytest.approx(np.sqrt(5 / 3))
    )
    assert r["r2"] == pytest.approx(1 - 5 / 2)
    mc = classification_metrics(
        np.array(["a", "b", "c", "a"]), np.array(["a", "b", "b", "a"]), None, np.array(["a", "b", "c"]), None
    )
    # macro F1: a=1, b=2/3, c=0 -> 5/9
    assert mc["f1"] == pytest.approx(5 / 9)


class Spy(BaseEstimator, TransformerMixin):
    fitted_on: list[set] = []

    def fit(self, X, y=None):
        Spy.fitted_on.append(set(X.index))
        return self

    def transform(self, X):
        return X


def test_no_train_test_leakage(monkeypatch):
    df = _clf_df(200)
    df.index = pd.RangeIndex(1000, 1200)
    orig = A.build_preprocessor

    def spy_pre(plan):
        from sklearn.pipeline import Pipeline

        return Pipeline([("spy", Spy()), ("pre", orig(plan))])

    monkeypatch.setattr(A, "build_preprocessor", spy_pre)
    Spy.fitted_on = []
    cfg = AutoMLConfig(
        target="y",
        problem_type="classification",
        exclude=["row_id"],
        models=["Logistic Regression"],
        n_repeats=1,
        seed=3,
    )
    res = run_automl(df, cfg)
    from sklearn.model_selection import train_test_split

    _, X_te = train_test_split(
        df.drop(columns=["y"]), test_size=0.2, random_state=3, stratify=df["y"].astype(str)
    )
    test_idx = set(X_te.index)
    assert Spy.fitted_on and all(not (s & test_idx) for s in Spy.fitted_on)
    assert res.n_test == len(test_idx)


def test_frequency_encoder_unseen_and_train_only():
    enc = FrequencyEncoder().fit(pd.DataFrame({"c": ["a", "a", "b", "c"]}))
    out = enc.transform(pd.DataFrame({"c": ["a", "zzz"]}))
    assert out[:, 0].tolist() == [0.5, 0.0]


def test_run_classification_regression_and_honesty():
    res = run_automl(
        _clf_df(), AutoMLConfig(target="y", problem_type="classification", exclude=["row_id"], n_repeats=1)
    )
    assert res.ranking[-1] == "Baseline" and res.beats_baseline
    assert {m.name for m in res.models} >= {
        "Baseline",
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting",
        "Decision Tree",
    }
    assert all("mean" in v and "std" in v for v in res.models[1].cv.values())
    assert res.confusion and res.importance and res.importance[0]["feature"] in ("x1", "x2")
    assert "universally" in res.recommendation and res.reproducibility["seed"] == 42
    noise = pd.DataFrame(
        {"x": np.random.default_rng(5).normal(size=150), "y": np.random.default_rng(6).integers(0, 2, 150)}
    )
    r2 = run_automl(
        noise,
        AutoMLConfig(
            target="y",
            problem_type="classification",
            n_repeats=1,
            models=["Logistic Regression", "Decision Tree"],
        ),
    )
    assert not r2.beats_baseline or not r2.clear_winner
    df = pd.read_csv(SAMPLES / "diabetes.csv")
    rr = run_automl(
        df, AutoMLConfig(target="progression", problem_type="regression", n_repeats=1, log_target=True)
    )
    assert rr.primary_metric == "rmse" and not rr.higher_is_better and rr.ranking[-1] == "Baseline"


def test_no_clear_winner_recommends_simpler(monkeypatch):
    df = pd.read_csv(SAMPLES / "iris.csv")
    res = run_automl(df, AutoMLConfig(target="species", problem_type="classification", n_repeats=1))
    if not res.clear_winner:
        assert "No clear winner" in res.recommendation
        top2 = [n for n in res.ranking if n != "Baseline"][:2]
        assert res.recommended == min(top2, key=lambda n: A.COMPLEXITY[n])


def test_time_split_unseen_categories_and_cancel():
    n = 200
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "d": pd.date_range("2020-01-01", periods=n),
            "x": rng.normal(size=n),
            "c": ["old"] * 150 + ["new"] * 50,
        }
    )
    df["y"] = (df["x"] > 0).astype(int)
    res = run_automl(
        df,
        AutoMLConfig(
            target="y",
            problem_type="classification",
            split="time",
            time_column="d",
            models=["Logistic Regression"],
        ),
    )
    assert res.n_test == 40 and res.config.split == "time"  # test rows contain the unseen category 'new'
    calls = []

    def progress(f, msg):
        calls.append(msg)
        return len(calls) < 3

    with pytest.raises(ValueError, match="cancelled"):
        run_automl(
            _clf_df(), AutoMLConfig(target="y", problem_type="classification", exclude=["row_id"]), progress
        )


def test_time_limit_and_high_cardinality():
    df = _clf_df(300)
    df["hc"] = [f"v{i % 120}" for i in range(300)]
    df["txt"] = [
        "a long free text description that goes on and on and on for many characters " + str(i)
        for i in range(300)
    ]
    res = run_automl(
        df,
        AutoMLConfig(
            target="y",
            problem_type="classification",
            exclude=["row_id"],
            time_limit_per_model=0.0,
            models=["Random Forest"],
        ),
    )
    rf = next(m for m in res.models if m.name == "Random Forest")
    assert rf.status == "time_limit" and rf.folds_done == 1
    assert "hc" in res.feature_handling["high_cardinality"] and "txt" in res.feature_handling["dropped_text"]
    assert any("frequency encoding" in w for w in res.warnings)
