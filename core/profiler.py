"""Dataset profiling: types, missingness, duplicates, suspicious values, targets and leakage hints."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from core.parsing import NUMERIC_SENTINELS, STRING_SENTINELS, best_date_format, date_order, numeric_text_ratio
from core.schemas import ColumnProfile, DatasetProfile
from core.stats import association, is_id_like, is_numeric

NONNEG_NAME = re.compile(
    r"(^|_|\b)(age|price|cost|count|qty|quantity|salary|income|amount|height|weight|duration|tenure|years?|"
    r"distance|area|size|num|number|charges?|fee|sales|revenue|rooms?|population)(_|\b|$)",
    re.I,
)
TARGET_NAME = re.compile(
    r"^(target|label|class|outcome|y|churn|churned|exited|default|is_fraud|fraud|survived|diagnosis|price|"
    r"saleprice|sales|revenue|salary|quality|result|status|attrition|progression|species)$",
    re.I,
)


def _semantic(s: pd.Series, name: str, n_unique: int) -> str:
    nonnull = s.dropna()
    if nonnull.empty:
        return "empty"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if is_id_like(s, name):
        return "id"
    if is_numeric(s):
        if n_unique == 2 and set(np.unique(nonnull)) <= {0, 1}:
            return "boolean"
        return "numeric"
    as_str = nonnull.astype(str)
    if n_unique == 2 and set(as_str.str.lower().unique()) in ({"yes", "no"}, {"true", "false"}, {"y", "n"}):
        return "boolean"
    if as_str.str.len().mean() > 50 or (n_unique / len(nonnull) > 0.5 and as_str.str.count(" ").mean() >= 3):
        return "text"
    return "categorical"


def profile_column(s: pd.Series, name: str, n_rows: int) -> ColumnProfile:
    n_missing = int(s.isna().sum())
    nonnull = s.dropna()
    n_unique = int(nonnull.nunique())
    sem = _semantic(s, name, n_unique)
    cp = ColumnProfile(
        name=name,
        dtype=str(s.dtype),
        semantic=sem,  # type: ignore[arg-type]
        n_missing=n_missing,
        pct_missing=round(100.0 * n_missing / n_rows, 2) if n_rows else 0.0,
        n_unique=n_unique,
    )
    if nonnull.empty:
        return cp
    top_share = float(nonnull.value_counts(normalize=True).iloc[0])
    cp.is_constant = n_unique == 1
    cp.is_near_constant = (not cp.is_constant) and top_share >= 0.95 and n_rows >= 20
    if is_numeric(s):
        f = nonnull.astype(float)
        cp.stats = {
            "mean": float(f.mean()),
            "std": float(f.std()) if len(f) > 1 else 0.0,
            "min": float(f.min()),
            "q25": float(f.quantile(0.25)),
            "median": float(f.median()),
            "q75": float(f.quantile(0.75)),
            "max": float(f.max()),
            "skew": float(f.skew()) if len(f) > 2 else 0.0,  # type: ignore[arg-type]
            "zeros": int((f == 0).sum()),
        }
        sent = {str(v): int((f == v).sum()) for v in NUMERIC_SENTINELS if (f == v).any()}
        cp.sentinels = sent
        if NONNEG_NAME.search(name):
            cp.impossible_negatives = int(((f < 0) & ~f.isin(NUMERIC_SENTINELS)).sum())
    elif pd.api.types.is_datetime64_any_dtype(s):
        cp.stats = {"min": str(nonnull.min()), "max": str(nonnull.max())}
        cp.impossible_dates = int(((nonnull.dt.year < 1900) | (nonnull.dt.year > 2100)).sum())
    else:
        as_str = nonnull.astype(str)
        stripped = as_str.str.strip()
        cp.sentinels = {v: int((stripped == v).sum()) for v in STRING_SENTINELS if (stripped == v).any()}
        clean_vals = nonnull[~stripped.isin(STRING_SENTINELS)]
        num_ratio = numeric_text_ratio(clean_vals) if len(clean_vals) else 0.0
        cp.numeric_as_text = num_ratio >= 0.9 and sem != "id"
        cp.is_mixed_type = 0.2 <= num_ratio < 0.9
        if not cp.numeric_as_text and sem in ("categorical", "text", "id"):
            order = date_order(clean_vals)
            fmt, rate = (
                best_date_format(clean_vals)
                if order != "none" or as_str.str.contains(r"\d{4}-\d{1,2}-\d{1,2}").mean() > 0.8
                else (None, 0.0)
            )
            if rate >= 0.9 or order != "none":
                cp.date_ambiguity = order if order != "none" else "none"  # type: ignore[assignment]
                if fmt and rate >= 0.9:
                    cp.stats["date_format"] = fmt
                    cp.semantic = "datetime"
        lengths = as_str.str.len()
        cp.stats.update({"avg_length": float(lengths.mean()), "max_length": int(lengths.max())})
        cp.is_high_cardinality = cp.semantic == "categorical" and n_unique > 50 and n_unique > 0.05 * n_rows
        cp.top_values = [(str(k), int(v)) for k, v in nonnull.astype(str).value_counts().head(10).items()]
    if is_numeric(s) and n_unique <= 20:
        cp.top_values = [(str(k), int(v)) for k, v in nonnull.value_counts().head(10).items()]
    return cp


def _target_candidates(df: pd.DataFrame, cols: list[ColumnProfile]) -> list[str]:
    scored: list[tuple[int, str]] = []
    for i, c in enumerate(cols):
        if c.semantic in ("id", "empty", "text") or c.is_constant:
            continue
        score = 0
        if TARGET_NAME.match(c.name.strip()):
            score += 3
        if c.semantic == "boolean" or (c.semantic == "categorical" and 2 <= c.n_unique <= 10):
            score += 1
        if i == len(cols) - 1:
            score += 1
        if c.pct_missing > 20:
            score -= 1
        if score >= 2:
            scored.append((score, c.name))
    return [n for _, n in sorted(scored, key=lambda t: -t[0])][:5]


def profile_dataset(df: pd.DataFrame, target_hint: str | None = None) -> DatasetProfile:
    n_rows, n_cols = df.shape
    cols = [profile_column(df[c], str(c), n_rows) for c in df.columns]
    n_dup = int(df.duplicated().sum()) if n_rows else 0
    row_missing = df.isna().any(axis=1) if n_cols else pd.Series(dtype=bool)
    warnings: list[str] = []
    if n_rows == 0:
        warnings.append("No data rows: profiling shows column names only.")
    elif n_rows < 30:
        warnings.append(
            f"Only {n_rows} rows: statistics are unreliable and modelling needs at least 30 rows."
        )
    targets = _target_candidates(df, cols)
    if target_hint and target_hint in df.columns and target_hint not in targets:
        targets.insert(0, target_hint)
    leakage = [c.name for c in cols if c.semantic == "id"]
    if targets and n_rows >= 10:
        t = targets[0]
        t_num = is_numeric(df[t]) and df[t].nunique() > 10
        for c in cols:
            if c.name == t or c.name in leakage or c.semantic in ("empty", "text"):
                continue
            if c.n_unique > 0.5 * n_rows and not is_numeric(df[c.name]):
                continue
            if association(df[c.name], df[t], t_num) >= 0.98:
                leakage.append(c.name)
    return DatasetProfile(
        n_rows=n_rows,
        n_cols=n_cols,
        n_duplicate_rows=n_dup,
        pct_rows_with_missing=round(100.0 * float(row_missing.mean()), 2) if n_rows else 0.0,
        total_missing_cells=int(df.isna().sum().sum()),
        columns=cols,
        potential_targets=targets,
        potential_leakage=leakage,
        warnings=warnings,
    )
