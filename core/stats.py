"""Small statistical helpers shared by the profiler, EDA and the leakage guard."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

ID_NAME = re.compile(
    r"(^|[_\s\-])(id|uuid|guid|key|code|number|no|nr)$|^id[_\s\-]|^(index|row|serial)$", re.I
)


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def is_id_like(s: pd.Series, name: str) -> bool:
    """Column that identifies rows rather than describing them."""
    nonnull = s.dropna()
    n = len(nonnull)
    if n < 5:
        return False
    uniq_ratio = nonnull.nunique() / n
    if pd.api.types.is_float_dtype(s) and not np.allclose(nonnull, np.round(nonnull)):
        return False
    if ID_NAME.search(name.strip()) and uniq_ratio > 0.9:
        return True
    if uniq_ratio == 1.0:
        if pd.api.types.is_integer_dtype(s):
            d = np.diff(np.sort(nonnull.to_numpy()))
            return bool(len(d) and (d == 1).all())
        if not is_numeric(s) and not pd.api.types.is_datetime64_any_dtype(s):
            lengths = nonnull.astype(str).str.len()
            return bool(lengths.max() <= 40 and nonnull.astype(str).str.count(r"\s").mean() < 1)
    return False


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    tab = pd.crosstab(x, y)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return 0.0
    n = tab.to_numpy().sum()
    expected = np.outer(tab.sum(axis=1), tab.sum(axis=0)) / n
    chi2 = float(((tab.to_numpy() - expected) ** 2 / np.where(expected == 0, 1, expected)).sum())
    k = min(tab.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Eta: how much of a numeric variable's variance is explained by a categorical one (0..1)."""
    df = pd.DataFrame({"c": categories.astype(str), "v": values.astype(float)}).dropna()
    if df.empty or df["v"].var() == 0:
        return 0.0
    grand = df["v"].mean()
    g = df.groupby("c")["v"]
    ss_between = float((g.count() * (g.mean() - grand) ** 2).sum())
    ss_total = float(((df["v"] - grand) ** 2).sum())
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else 0.0


def association(feature: pd.Series, target: pd.Series, target_is_numeric: bool) -> float:
    """Strength of association in [0, 1], choosing a measure by type (|Spearman|, eta, Cramér's V)."""
    mask = feature.notna() & target.notna()
    f, t = feature[mask], target[mask]
    if len(f) < 3 or f.nunique() < 2 or t.nunique() < 2:
        return 0.0
    f_num = is_numeric(f)
    if f_num and target_is_numeric:
        r = f.astype(float).corr(t.astype(float), method="spearman")
        return 0.0 if pd.isna(r) else float(abs(r))
    if target_is_numeric:
        return correlation_ratio(f, t)
    if f_num:
        return correlation_ratio(t, f)
    return cramers_v(f.astype(str), t.astype(str))


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def zscore_bounds(s: pd.Series, z: float = 3.0) -> tuple[float, float]:
    m, sd = float(s.mean()), float(s.std(ddof=0))
    return m - z * sd, m + z * sd
