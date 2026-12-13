"""AutoML-lite: target validation, leakage guard, leak-free pipelines, repeated CV, honest comparison.

All preprocessing that learns from data (imputation, scaling, encoding, frequency maps) lives inside a
scikit-learn Pipeline/ColumnTransformer, so it is fit on training folds only.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel, Field
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.stats import association, is_id_like, is_numeric

MIN_ROWS = 30
MAX_CLASSES = 50
HIGH_CARDINALITY = 50
LEAK_THRESHOLD = 0.98
IMBALANCE_WARN = 0.10
COMPLEXITY = {
    "Baseline": 0,
    "Logistic Regression": 1,
    "Ridge Regression": 1,
    "Decision Tree": 2,
    "Random Forest": 3,
    "Gradient Boosting": 4,
}

ProblemType = Literal["classification", "regression"]


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- transformers
class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Replace each category by its relative frequency in the training data (unseen -> 0)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> FrequencyEncoder:
        X = pd.DataFrame(X)
        self.maps_ = [X[c].astype(str).value_counts(normalize=True).to_dict() for c in X.columns]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X)
        cols = [
            X[c].astype(str).map(m).fillna(0.0).to_numpy(dtype=float)
            for c, m in zip(X.columns, self.maps_, strict=True)
        ]
        return np.column_stack(cols) if cols else np.empty((len(X), 0))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.asarray([f"freq_{i}" for i in range(len(self.maps_))], dtype=object)


class DateFeatures(BaseEstimator, TransformerMixin):
    """Stateless: year, month, day-of-week from datetime columns (NaT -> -1)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> DateFeatures:
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X)
        out = []
        for c in X.columns:
            d = pd.to_datetime(X[c], errors="coerce")
            out += [
                d.dt.year.fillna(-1).to_numpy(float),
                d.dt.month.fillna(-1).to_numpy(float),
                d.dt.dayofweek.fillna(-1).to_numpy(float),
            ]
        return np.column_stack(out) if out else np.empty((len(X), 0))


# ---------------------------------------------------------------- schemas
class LeakFlag(BaseModel):
    column: str
    reason: str
    score: float = 0.0


class TargetCheck(BaseModel):
    problem_type: ProblemType
    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    n_missing_target: int = 0
    n_classes: int = 0
    imbalanced: bool = False
    offer_log_transform: bool = False
    datetime_columns: list[str] = Field(default_factory=list)


class AutoMLConfig(BaseModel):
    target: str
    problem_type: ProblemType
    exclude: list[str] = Field(default_factory=list)
    split: Literal["random", "time"] = "random"
    time_column: str | None = None
    test_size: float = 0.2
    n_splits: int = 5
    n_repeats: int = 2
    seed: int = 42
    class_weight: bool = False
    log_target: bool = False
    time_limit_per_model: float = 60.0
    models: list[str] = Field(default_factory=list)  # empty -> all


class ModelResult(BaseModel):
    name: str
    cv: dict[str, dict[str, float]] = Field(default_factory=dict)
    holdout: dict[str, float] = Field(default_factory=dict)
    fit_seconds: float = 0.0
    folds_done: int = 0
    status: Literal["ok", "time_limit", "failed", "cancelled"] = "ok"
    message: str = ""


class AutoMLResult(BaseModel):
    config: AutoMLConfig
    primary_metric: str
    higher_is_better: bool
    n_train: int
    n_test: int
    features_used: list[str]
    feature_handling: dict[str, list[str]]
    warnings: list[str]
    models: list[ModelResult]
    ranking: list[str]
    recommended: str
    clear_winner: bool
    recommendation: str
    beats_baseline: bool
    labels: list[str] = Field(default_factory=list)
    confusion: list[list[int]] = Field(default_factory=list)
    importance: list[dict[str, Any]] = Field(default_factory=list)
    local_explanations: list[dict[str, Any]] = Field(default_factory=list)
    reproducibility: dict[str, Any] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------- validation & leakage
def infer_problem_type(y: pd.Series) -> ProblemType:
    nonnull = y.dropna()
    if not is_numeric(nonnull) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if nonnull.nunique() <= 10 and np.allclose(nonnull, np.round(nonnull)):
        return "classification"
    return "regression"


def validate_target(df: pd.DataFrame, target: str, problem_type: ProblemType | None = None) -> TargetCheck:
    if target not in df.columns:
        return TargetCheck(
            problem_type="classification", ok=False, errors=[f"Target '{target}' is not a column."]
        )
    y = df[target]
    if pd.api.types.is_datetime64_any_dtype(y):
        return TargetCheck(
            problem_type="regression",
            ok=False,
            errors=["A datetime target needs time-series modelling, which is not part of this MVP."],
        )
    ptype = problem_type or infer_problem_type(y)
    chk = TargetCheck(problem_type=ptype, ok=True)
    chk.n_missing_target = int(y.isna().sum())
    if chk.n_missing_target:
        chk.warnings.append(f"{chk.n_missing_target} rows with a missing target are excluded from modelling.")
    yy = y.dropna()
    if yy.nunique() < 2:
        chk.errors.append("The target has a single value; there is nothing to predict.")
    if len(yy) < MIN_ROWS:
        chk.errors.append(f"Only {len(yy)} rows with a target; at least {MIN_ROWS} are required.")
    if ptype == "classification":
        vc = yy.astype(str).value_counts()
        chk.n_classes = int(vc.size)
        if vc.size > MAX_CLASSES:
            chk.errors.append(
                f"{vc.size} classes (max {MAX_CLASSES}). Is this really a classification target? Try regression."
            )
        elif vc.size >= 2:
            share = float(vc.iloc[-1] / vc.sum())
            if share < IMBALANCE_WARN:
                chk.imbalanced = True
                chk.warnings.append(
                    f"Imbalanced target: smallest class is {share:.1%} of rows. Stratified splits are used; "
                    "consider class weights and focus on F1/recall rather than accuracy."
                )
            if vc.iloc[-1] < 2:
                chk.errors.append("At least one class has fewer than 2 rows; remove or merge rare classes.")
    else:
        if not is_numeric(yy):
            chk.errors.append("Regression needs a numeric target.")
        elif yy.skew() > 1 and yy.min() > -1:
            chk.offer_log_transform = True
            chk.warnings.append(
                f"The target is right-skewed (skewness {yy.skew():.2f}); a log transform may help."
            )
    chk.datetime_columns = [
        c for c in df.columns if c != target and pd.api.types.is_datetime64_any_dtype(df[c])
    ]
    if chk.datetime_columns:
        chk.warnings.append(
            "Datetime columns found: a time-based split (train on the past, test on the future) is available."
        )
    chk.ok = not chk.errors
    return chk


def leakage_guard(df: pd.DataFrame, target: str, problem_type: ProblemType) -> list[LeakFlag]:
    flags: list[LeakFlag] = []
    data = df[df[target].notna()]
    y = data[target]
    t_num = problem_type == "regression"
    for c in data.columns:
        if c == target:
            continue
        s = data[c]
        if s.notna().sum() < 3:
            continue
        if is_id_like(s, str(c)):
            flags.append(
                LeakFlag(column=c, reason="ID-like column (identifies rows; models memorise it)", score=1.0)
            )
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        if not t_num:
            grp = data.groupby(y.astype(str))[c].nunique(dropna=True)
            if s.nunique() > 1 and (grp <= 1).all() and s.nunique() <= y.nunique():
                flags.append(
                    LeakFlag(
                        column=c,
                        reason="Deterministic function of the target (each class has exactly one value)",
                        score=1.0,
                    )
                )
                continue
        if not is_numeric(s) and s.nunique() > 0.5 * len(s):
            continue
        a = association(s, y, t_num)
        if a >= LEAK_THRESHOLD:
            flags.append(
                LeakFlag(
                    column=c, reason=f"Near-perfect association with the target ({a:.3f})", score=round(a, 4)
                )
            )
    return flags


# ---------------------------------------------------------------- pipelines
def feature_plan(X: pd.DataFrame) -> dict[str, list[str]]:
    plan: dict[str, list[str]] = {
        "numeric": [],
        "categorical": [],
        "high_cardinality": [],
        "datetime": [],
        "dropped_text": [],
        "dropped_empty": [],
    }
    for c in X.columns:
        s = X[c]
        if s.notna().sum() == 0:
            plan["dropped_empty"].append(c)
        elif pd.api.types.is_datetime64_any_dtype(s):
            plan["datetime"].append(c)
        elif is_numeric(s):
            plan["numeric"].append(c)
        else:
            st = s.dropna().astype(str)
            if st.str.len().mean() > 50:
                plan["dropped_text"].append(c)
            elif st.nunique() > HIGH_CARDINALITY:
                plan["high_cardinality"].append(c)
            else:
                plan["categorical"].append(c)
    return plan


def prepare_X(X: pd.DataFrame, plan: dict[str, list[str]]) -> pd.DataFrame:
    """Stateless typing: categorical columns become strings (NaN kept), booleans become strings."""
    out = X[plan["numeric"] + plan["categorical"] + plan["high_cardinality"] + plan["datetime"]].copy()
    for c in plan["categorical"] + plan["high_cardinality"]:
        out[c] = (
            out[c]
            .astype(object)
            .where(out[c].notna(), np.nan)
            .map(lambda v: v if v is np.nan or v != v else str(v))
        )
    for c in plan["numeric"]:
        out[c] = out[c].astype(float)
    return out


def build_preprocessor(plan: dict[str, list[str]]) -> ColumnTransformer:
    parts: list[tuple[str, Any, list[str]]] = []
    if plan["numeric"]:
        parts.append(
            (
                "num",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                plan["numeric"],
            )
        )
    if plan["categorical"]:
        parts.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                plan["categorical"],
            )
        )
    if plan["high_cardinality"]:
        parts.append(("freq", FrequencyEncoder(), plan["high_cardinality"]))
    if plan["datetime"]:
        parts.append(("date", DateFeatures(), plan["datetime"]))
    return ColumnTransformer(parts, remainder="drop")


def candidate_models(ptype: ProblemType, seed: int, class_weight: bool) -> dict[str, BaseEstimator]:
    cw = "balanced" if class_weight else None
    if ptype == "classification":
        return {
            "Baseline": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=cw),
            "Decision Tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=seed, class_weight=cw),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=seed, class_weight=cw
            ),
            "Gradient Boosting": HistGradientBoostingClassifier(
                max_iter=200, random_state=seed, class_weight=cw
            ),
        }
    return {
        "Baseline": DummyRegressor(strategy="mean"),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=5, random_state=seed),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=seed
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=200, random_state=seed),
    }


# ---------------------------------------------------------------- metrics
def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None, classes: np.ndarray, pos_label: Any
) -> dict[str, float]:
    binary = len(classes) == 2
    avg: Any = "binary" if binary else "macro"
    kw: dict[str, Any] = {"pos_label": pos_label} if binary else {}
    m = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0, **kw)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0, **kw)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0, **kw)),
    }
    if proba is not None and len(np.unique(y_true)) == len(classes):
        try:
            if binary:
                idx = list(classes).index(pos_label)
                m["roc_auc"] = float(roc_auc_score(y_true == pos_label, proba[:, idx]))
            else:
                m["roc_auc"] = float(roc_auc_score(y_true, proba, multi_class="ovr", labels=classes))
        except ValueError:
            pass
    return m


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------- main entry
def run_automl(
    df: pd.DataFrame,
    cfg: AutoMLConfig,
    progress: Callable[[float, str], bool] | None = None,
) -> AutoMLResult:
    """Train and compare models. `progress(frac, msg)` returning False cancels (cooperatively, between folds)."""

    state = {"cancelled": False}

    def tick(frac: float, msg: str) -> None:
        if state["cancelled"]:
            return
        if progress is not None and progress(min(1.0, frac), msg) is False:
            state["cancelled"] = True
            raise Cancelled()

    warnings: list[str] = []
    data = df[df[cfg.target].notna()].copy()
    chk = validate_target(data, cfg.target, cfg.problem_type)
    if not chk.ok:
        raise ValueError(" ".join(chk.errors))
    warnings += [w for w in chk.warnings if "Datetime columns" not in w]
    if cfg.split == "time":
        if not cfg.time_column or cfg.time_column not in data.columns:
            raise ValueError("Time-based split needs a datetime column.")
        data = data.sort_values(cfg.time_column, kind="mergesort")
    X_raw = data.drop(columns=[cfg.target] + [c for c in cfg.exclude if c in data.columns])
    plan = feature_plan(X_raw)
    if plan["high_cardinality"]:
        warnings.append(
            f"High-cardinality categorical columns use frequency encoding: {', '.join(plan['high_cardinality'])}."
        )
    if plan["dropped_text"]:
        warnings.append(f"Free-text columns are not used as features: {', '.join(plan['dropped_text'])}.")
    if plan["dropped_empty"]:
        warnings.append(f"Empty columns are not used: {', '.join(plan['dropped_empty'])}.")
    X = prepare_X(X_raw, plan)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after exclusions.")
    is_clf = cfg.problem_type == "classification"
    y = data[cfg.target].astype(str).to_numpy() if is_clf else data[cfg.target].astype(float).to_numpy()
    classes = np.unique(y) if is_clf else np.array([])
    pos_label: Any = None
    if is_clf and len(classes) == 2:
        counts = pd.Series(y).value_counts()
        pos_label = counts.index[-1]  # minority class is the positive class
    if cfg.split == "time":
        n_test = max(1, int(round(len(X) * cfg.test_size)))
        X_tr, X_te, y_tr, y_te = X.iloc[:-n_test], X.iloc[-n_test:], y[:-n_test], y[-n_test:]
        splitter: Any = TimeSeriesSplit(n_splits=min(cfg.n_splits, max(2, len(X_tr) // 10)))
        n_folds_total = splitter.n_splits
    else:
        strat = y if is_clf else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=cfg.test_size, random_state=cfg.seed, stratify=strat
        )
        if is_clf:
            min_class = int(pd.Series(y_tr).value_counts().min())
            k = max(2, min(cfg.n_splits, min_class))
            if k < cfg.n_splits:
                warnings.append(
                    f"Cross-validation uses {k} folds because the smallest class has only {min_class} training rows."
                )
            splitter = RepeatedStratifiedKFold(n_splits=k, n_repeats=cfg.n_repeats, random_state=cfg.seed)
            n_folds_total = k * cfg.n_repeats
        else:
            splitter = RepeatedKFold(n_splits=cfg.n_splits, n_repeats=cfg.n_repeats, random_state=cfg.seed)
            n_folds_total = cfg.n_splits * cfg.n_repeats
    models = candidate_models(cfg.problem_type, cfg.seed, cfg.class_weight)
    if cfg.models:
        models = {k: v for k, v in models.items() if k in cfg.models or k == "Baseline"}
    pre = build_preprocessor(plan)

    def make(est: BaseEstimator) -> Pipeline:
        model: Any = clone(est)
        if not is_clf and cfg.log_target and not isinstance(est, DummyRegressor):
            model = TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)
        return Pipeline([("prep", clone(pre)), ("model", model)])

    def evaluate(pipe: Pipeline, Xv: pd.DataFrame, yv: np.ndarray) -> dict[str, float]:
        pred = pipe.predict(Xv)
        if is_clf:
            proba = pipe.predict_proba(Xv) if hasattr(pipe, "predict_proba") else None
            return classification_metrics(yv, pred, proba, np.asarray(pipe.classes_), pos_label)
        return regression_metrics(yv, pred)

    results: list[ModelResult] = []
    fitted: dict[str, Pipeline] = {}
    total_steps = len(models) * (n_folds_total + 1)
    step = 0
    cancelled = False
    for name, est in models.items():
        mr = ModelResult(name=name)
        fold_metrics: list[dict[str, float]] = []
        t0 = time.perf_counter()
        try:
            for tr_idx, va_idx in splitter.split(X_tr, y_tr if is_clf else None):
                tick(step / total_steps, f"{name}: fold {len(fold_metrics) + 1}/{n_folds_total}")
                p = make(est).fit(X_tr.iloc[tr_idx], y_tr[tr_idx])
                fold_metrics.append(evaluate(p, X_tr.iloc[va_idx], y_tr[va_idx]))
                step += 1
                if time.perf_counter() - t0 > cfg.time_limit_per_model:
                    mr.status = "time_limit"
                    mr.message = f"Stopped after {len(fold_metrics)} of {n_folds_total} folds (time limit {cfg.time_limit_per_model:.0f}s)."
                    step += n_folds_total - len(fold_metrics)
                    break
            tick(step / total_steps, f"{name}: fitting on the full training set")
            final = make(est).fit(X_tr, y_tr)
            mr.holdout = evaluate(final, X_te, y_te)
            fitted[name] = final
            step += 1
        except Cancelled:
            mr.status = "cancelled"
            mr.message = "Cancelled by the user."
            cancelled = True
        except Exception as e:  # one failing model must not stop the comparison
            mr.status = "failed"
            mr.message = f"{type(e).__name__}: {str(e)[:200]}"
        mr.fit_seconds = round(time.perf_counter() - t0, 2)
        mr.folds_done = len(fold_metrics)
        keys = sorted({k for m in fold_metrics for k in m})
        mr.cv = {
            k: {
                "mean": float(np.mean([m[k] for m in fold_metrics if k in m])),
                "std": float(np.std([m[k] for m in fold_metrics if k in m], ddof=1))
                if len(fold_metrics) > 1
                else 0.0,
            }
            for k in keys
        }
        results.append(mr)
        if cancelled:
            break
    tick(1.0, "Comparing models")
    primary = "f1" if is_clf else "rmse"
    hib = is_clf
    usable = [r for r in results if r.cv.get(primary) and r.name in fitted]
    if not usable:
        raise ValueError("No model finished; nothing to compare." + (" (cancelled)" if cancelled else ""))
    ranked = sorted(usable, key=lambda r: -r.cv[primary]["mean"] if hib else r.cv[primary]["mean"])
    best = ranked[0]
    non_base = [r for r in ranked if r.name != "Baseline"]
    clear = True
    recommended = best
    text: list[str] = []
    if len(non_base) >= 2:
        a, b = non_base[0], non_base[1]
        diff = abs(a.cv[primary]["mean"] - b.cv[primary]["mean"])
        sd = max(a.cv[primary]["std"], b.cv[primary]["std"])
        if diff < sd:
            clear = False
            recommended = min((a, b), key=lambda r: COMPLEXITY.get(r.name, 9))
            text.append(
                f"No clear winner: {a.name} and {b.name} differ by {diff:.4f} in mean {primary.upper()}, less than one "
                f"standard deviation ({sd:.4f}). The simpler model, {recommended.name}, is recommended."
            )
        else:
            recommended = a
            text.append(
                f"{a.name} has the best mean cross-validated {primary.upper()} ({a.cv[primary]['mean']:.4f} ± {a.cv[primary]['std']:.4f})."
            )
    elif non_base:
        recommended = non_base[0]
    base = next((r for r in results if r.name == "Baseline" and r.cv.get(primary)), None)
    beats = True
    if base is not None:
        gap = (recommended.cv[primary]["mean"] - base.cv[primary]["mean"]) * (1 if hib else -1)
        beats = gap > max(recommended.cv[primary]["std"], base.cv[primary]["std"])
        if not beats:
            text.append(
                "The recommended model does not beat the baseline by more than one standard deviation; the features may carry little signal for this target."
            )
    text.append(
        "This result is specific to this dataset, its cleaning and this experimental setup (seeded random splits, default "
        "hyper-parameters). No model is universally best."
    )
    if cancelled:
        text.append("Training was cancelled; results are partial.")
    res = AutoMLResult(
        config=cfg,
        primary_metric=primary,
        higher_is_better=hib,
        n_train=len(X_tr),
        n_test=len(X_te),
        features_used=list(X.columns),
        feature_handling=plan,
        warnings=warnings,
        models=results,
        ranking=[r.name for r in ranked],
        recommended=recommended.name,
        clear_winner=clear,
        recommendation=" ".join(text),
        beats_baseline=beats,
    )
    final = fitted[recommended.name]
    if is_clf:
        res.labels = [str(c) for c in classes]
        res.confusion = confusion_matrix(y_te, final.predict(X_te), labels=classes).tolist()
    try:
        tick(1.0, "Permutation importance")
        scoring = "f1_macro" if is_clf else "neg_root_mean_squared_error"
        pi = permutation_importance(final, X_te, y_te, n_repeats=5, random_state=cfg.seed, scoring=scoring)
        res.importance = sorted(
            [
                {"feature": c, "mean": float(m), "std": float(s)}
                for c, m, s in zip(X.columns, pi.importances_mean, pi.importances_std, strict=True)
            ],
            key=lambda d: -d["mean"],
        )
        res.local_explanations = local_explanations(final, X_tr, X_te, is_clf, res.importance[:5])
    except Cancelled:
        pass
    except Exception as e:
        warnings.append(f"Permutation importance could not be computed: {str(e)[:120]}")
    res.reproducibility = {
        "seed": cfg.seed,
        "python": platform.python_version(),
        "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "cv": f"{type(splitter).__name__} ({n_folds_total} folds)",
        "test_size": cfg.test_size,
        "split": cfg.split,
    }
    res.summary = summarize(res)
    return res


def local_explanations(
    model: Pipeline,
    X_tr: pd.DataFrame,
    X_te: pd.DataFrame,
    is_clf: bool,
    top: list[dict[str, Any]],
    n: int = 3,
) -> list[dict[str, Any]]:
    """For a few test rows: change in prediction when one feature is set to a typical training value."""
    ref = {
        c: (
            X_tr[c].median()
            if is_numeric(X_tr[c])
            else X_tr[c].mode(dropna=True).iloc[0]
            if X_tr[c].notna().any()
            else np.nan
        )
        for c in X_tr.columns
    }
    out = []
    for i in range(min(n, len(X_te))):
        row = X_te.iloc[[i]]
        if is_clf:
            proba = model.predict_proba(row)[0]
            k = int(np.argmax(proba))
            base_val, label = float(proba[k]), str(model.classes_[k])
        else:
            base_val, label = float(model.predict(row)[0]), ""
        effects = []
        for f in [t["feature"] for t in top]:
            alt = row.copy()
            alt[f] = ref[f]
            v = float(model.predict_proba(alt)[0][k]) if is_clf else float(model.predict(alt)[0])
            effects.append({"feature": f, "value": str(row[f].iloc[0]), "effect": round(base_val - v, 4)})
        out.append(
            {
                "row": int(i),
                "prediction": label or round(base_val, 4),
                "score": round(base_val, 4),
                "effects": effects,
            }
        )
    return out


def summarize(res: AutoMLResult) -> dict[str, Any]:
    """Facts for the insight reporter and PDF (statements carry their own numbers)."""
    pm = res.primary_metric
    facts: list[dict[str, Any]] = []
    for r in res.models:
        if pm in r.cv:
            m, s = round(r.cv[pm]["mean"], 3), round(r.cv[pm]["std"], 3)
            facts.append(
                {
                    "statement": f"{r.name}: cross-validated {pm.upper()} {m} ± {s}.",
                    "values": {"model": r.name, "mean": m, "std": s},
                }
            )
    facts.append({"statement": res.recommendation, "values": {"model": res.recommended}})
    for imp in res.importance[:3]:
        v = round(imp["mean"], 3)
        facts.append(
            {
                "statement": f"Permutation importance of '{imp['feature']}' is {v} (drop in score when shuffled; not a causal effect).",
                "values": {"feature": imp["feature"], "importance": v},
            }
        )
    lims = ["Feature importance reflects this model's use of the features, not causal effects."]
    if not res.beats_baseline:
        lims.append("Models do not clearly beat the baseline.")
    if res.n_train < 200:
        lims.append(f"Small training set ({res.n_train} rows): model estimates are uncertain.")
    return {"facts": facts, "limitations": lims}
