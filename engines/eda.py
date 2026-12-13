"""Automated EDA: rule-based chart selection, summary statistics and Plotly figures."""

from __future__ import annotations

from typing import Any, Literal

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from core.profiler import profile_dataset
from core.schemas import DatasetProfile
from core.stats import iqr_bounds, is_numeric
from engines.theme import MAX_ALL_PAIRS

MAX_NUMERIC_CHARTS = 12
MAX_CATEGORICAL_CHARTS = 12
MAX_HEATMAP_COLS = 30
MAX_CATEGORIES = 20
MAX_SCATTER_POINTS = 5000
MAX_SCATTER_PAIRS = 3

ChartKind = Literal[
    "type_treemap",
    "missing_bar",
    "missing_matrix",
    "histogram",
    "violin",
    "ecdf",
    "ridgeline",
    "treemap",
    "lollipop",
    "sunburst",
    "heatmap",
    "splom",
    "density",
    "scatter",
    "timeline",
    "violin_by_target",
    "stack_by_target",
    "parallel_categories",
    "radar",
]
Section = Literal["overview", "distributions", "categories", "relationships", "target", "quality", "time"]


class ChartSpec(BaseModel):
    kind: ChartKind
    section: Section = "overview"
    columns: list[str]
    title: str
    reason: str
    note: str = ""


class EDAResult(BaseModel):
    n_rows: int
    n_cols: int
    numeric_summary: dict[str, dict[str, float]] = Field(default_factory=dict)
    categorical_summary: dict[str, dict[str, Any]] = Field(default_factory=dict)
    missing: dict[str, float] = Field(default_factory=dict)
    pearson: dict[str, dict[str, float]] = Field(default_factory=dict)
    spearman: dict[str, dict[str, float]] = Field(default_factory=dict)
    top_pairs: list[dict[str, Any]] = Field(default_factory=list)
    outliers: dict[str, int] = Field(default_factory=dict)
    target: str | None = None
    target_associations: list[dict[str, Any]] = Field(default_factory=list)
    charts: list[ChartSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _usable_numeric(df: pd.DataFrame, prof: DatasetProfile) -> list[str]:
    return [
        c.name
        for c in prof.columns
        if c.semantic == "numeric"
        and not c.is_constant
        and is_numeric(df[c.name])
        and df[c.name].notna().sum() >= 2
    ]


def _usable_categorical(df: pd.DataFrame, prof: DatasetProfile) -> list[str]:
    return [
        c.name
        for c in prof.columns
        if c.semantic in ("categorical", "boolean") and not c.is_constant and df[c.name].notna().any()
    ]


def select_charts(
    df: pd.DataFrame, prof: DatasetProfile, target: str | None = None, eda: EDAResult | None = None
) -> tuple[list[ChartSpec], list[str]]:
    """Chart-selection rules by dtype, cardinality and size. Returns chart specs and disclosure notes."""
    charts: list[ChartSpec] = []
    notes: list[str] = []
    if len(df) == 0:
        return [], ["The dataset has no rows; no charts can be drawn."]

    def add(
        kind: ChartKind, section: Section, cols: list[str], title: str, reason: str, note: str = ""
    ) -> None:
        charts.append(
            ChartSpec(kind=kind, section=section, columns=cols, title=title, reason=reason, note=note)
        )

    skipped = [c.name for c in prof.columns if c.semantic == "empty" or c.is_constant]
    if skipped:
        notes.append(f"Skipped {len(skipped)} empty or single-value column(s): {', '.join(skipped[:10])}.")
    add(
        "type_treemap",
        "overview",
        [],
        "Column anatomy: types and distinct values",
        "always",
        "Box size = number of distinct values.",
    )
    if prof.total_missing_cells:
        add("missing_bar", "quality", [], "Missing values per column (%)", "the dataset has missing values")
        add(
            "missing_matrix",
            "quality",
            [],
            "Where values are missing (rows × columns)",
            "nullity pattern",
            "Each dark cell is a missing value; up to 300 evenly spaced rows are shown.",
        )
    num = _usable_numeric(df, prof)
    if len(num) > MAX_NUMERIC_CHARTS:
        ranked = sorted(
            num,
            key=lambda c: (
                -float(df[c].std() / (abs(df[c].mean()) + 1e-9)) if df[c].std() == df[c].std() else 0
            ),
        )
        notes.append(
            f"{len(num)} numeric columns: distribution charts shown for the first {MAX_NUMERIC_CHARTS} by relative spread."
        )
        num_plot = ranked[:MAX_NUMERIC_CHARTS]
    else:
        num_plot = num
    if len(num_plot) >= 3:
        add(
            "ridgeline",
            "distributions",
            num_plot,
            "All numeric distributions at a glance (standardised)",
            "three or more numeric columns",
            "Each ridge is a column rescaled to z-scores so shapes can be compared.",
        )
    for c in num_plot:
        skew = prof.column(c).stats.get("skew", 0.0)
        n_u = prof.column(c).n_unique
        note = f"Strongly skewed (skewness {skew:.2f})." if abs(skew) > 2 else ""
        if n_u <= 15:
            add("lollipop", "distributions", [c], f"Values of {c}", "numeric with few distinct values", note)
        else:
            add("histogram", "distributions", [c], f"Distribution of {c}", "continuous numeric column", note)
            add("violin", "distributions", [c], f"Shape and outliers of {c}", "continuous numeric column")
    for c in num_plot[:4]:
        if prof.column(c).n_unique > 15:
            add(
                "ecdf",
                "distributions",
                [c],
                f"Cumulative distribution of {c}",
                "continuous numeric column",
                "Read off percentiles: the y-value is the share of rows at or below x.",
            )
    cats = _usable_categorical(df, prof)
    if len(cats) > MAX_CATEGORICAL_CHARTS:
        notes.append(
            f"{len(cats)} categorical columns: frequency charts shown for the first {MAX_CATEGORICAL_CHARTS}."
        )
    for c in cats[:MAX_CATEGORICAL_CHARTS]:
        n_u = prof.column(c).n_unique
        if n_u <= 12:
            add("treemap", "categories", [c], f"Share of each {c}", "categorical column with up to 12 values")
        else:
            add(
                "lollipop",
                "categories",
                [c],
                f"Most frequent values of {c}",
                "categorical column with many values",
                f"Top {MAX_CATEGORIES} of {n_u} values." if n_u > MAX_CATEGORIES else "",
            )
    small = [c for c in cats if prof.column(c).n_unique <= 8 and c != target]
    if len(small) >= 2:
        add(
            "sunburst",
            "categories",
            small[:2],
            f"{small[0]} → {small[1]}",
            "two low-cardinality categorical columns",
            "Inner ring = first column, outer ring = its breakdown by the second.",
        )
    if len(num) >= 2:
        hm = num[:MAX_HEATMAP_COLS]
        note = "Spearman (rank) correlation, lower triangle. Correlation is not causation."
        if len(num) > MAX_HEATMAP_COLS:
            note += f" Limited to the first {MAX_HEATMAP_COLS} numeric columns."
        add("heatmap", "relationships", hm, "Correlation map (Spearman)", "two or more numeric columns", note)
    dt = [
        c.name
        for c in prof.columns
        if pd.api.types.is_datetime64_any_dtype(df[c.name]) and df[c.name].notna().any()
    ]
    for c in dt[:3]:
        add("timeline", "time", [c], f"Records over time ({c})", "datetime column")
    if target and target in df.columns:
        t_num = is_numeric(df[target]) and df[target].nunique() > 10
        if not t_num:
            for c in num_plot[:6]:
                if c != target:
                    add(
                        "violin_by_target",
                        "target",
                        [c, target],
                        f"{c} by {target}",
                        "numeric feature vs categorical target",
                    )
            for c in cats[:4]:
                if c != target:
                    add(
                        "stack_by_target",
                        "target",
                        [c, target],
                        f"{target} mix within each {c}",
                        "categorical feature vs categorical target",
                    )
            pc = [c for c in cats if c != target and prof.column(c).n_unique <= 8][:3]
            if pc:
                add(
                    "parallel_categories",
                    "target",
                    pc + [target],
                    f"How categories flow into {target}",
                    "categorical features vs target",
                    "Ribbon width = number of rows; colour = target class.",
                )
            if len([c for c in num if c != target]) >= 3 and 2 <= df[target].nunique() <= MAX_ALL_PAIRS:
                add(
                    "radar",
                    "target",
                    [c for c in num if c != target][:8] + [target],
                    f"Average profile of each {target} class",
                    "3+ numeric features and up to 3 classes",
                    "Axis values are class means in standard deviations from the overall mean.",
                )
    if len(df) > MAX_SCATTER_POINTS:
        notes.append(f"Scatter plots use a random sample of {MAX_SCATTER_POINTS} rows (seed 0).")
    if eda is not None and eda.top_pairs:
        strongest = sorted(
            {c for p in eda.top_pairs[:6] for c in (p["a"], p["b"])},
            key=lambda c: num.index(c) if c in num else 99,
        )[:4]
        if len(strongest) >= 3:
            is_class_target = bool(
                target
                and target in df.columns
                and df[target].nunique() <= 20
                and not (is_numeric(df[target]) and df[target].nunique() > 10)
            )
            color_by = [str(target)] if is_class_target else []
            add(
                "splom",
                "relationships",
                strongest + color_by,
                "Pairwise view of the most related columns",
                "top correlated numeric columns",
                f"Coloured by {target} (up to 3 classes; the rest grouped as Other)." if color_by else "",
            )
        p0 = eda.top_pairs[0]
        if abs(p0["spearman"]) > 0.1:
            add(
                "density",
                "relationships",
                [p0["a"], p0["b"]],
                f"Where {p0['a']} and {p0['b']} concentrate",
                "strongest numeric pair",
                f"Spearman {p0['spearman']:.2f}, Pearson {p0['pearson']:.2f}. Correlation is not causation.",
            )
    return charts, notes


def compute_eda(df: pd.DataFrame, prof: DatasetProfile | None = None, target: str | None = None) -> EDAResult:
    prof = prof or profile_dataset(df)
    res = EDAResult(n_rows=len(df), n_cols=df.shape[1], target=target)
    if len(df) == 0:
        res.notes.append("No rows to analyse.")
        return res
    if len(df) == 1:
        res.notes.append("Only one row: spread, correlations and outliers cannot be computed.")
    num = _usable_numeric(df, prof)
    for c in num:
        s = df[c].dropna().astype(float)
        res.numeric_summary[c] = {
            "count": float(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std()) if len(s) > 1 else 0.0,
            "min": float(s.min()),
            "median": float(s.median()),
            "max": float(s.max()),
            "skew": float(s.skew()) if len(s) > 2 else 0.0,
        }
        if len(s) >= 4:
            lo, hi = iqr_bounds(s)
            res.outliers[c] = int(((s < lo) | (s > hi)).sum())
    for c in _usable_categorical(df, prof):
        vc = df[c].astype(str).where(df[c].notna()).value_counts()
        res.categorical_summary[c] = {
            "n_unique": int(vc.size),
            "top": str(vc.index[0]) if vc.size else "",
            "top_share_pct": round(100 * float(vc.iloc[0]) / float(vc.sum()), 1) if vc.size else 0.0,
        }
    res.missing = {c.name: c.pct_missing for c in prof.columns if c.n_missing}
    if len(num) >= 2 and len(df) >= 3:
        sub = df[num[:MAX_HEATMAP_COLS]].astype(float)
        pear, spear = sub.corr(method="pearson"), sub.corr(method="spearman")
        res.pearson = {
            a: {b: round(float(v), 4) for b, v in row.items() if v == v} for a, row in pear.to_dict().items()
        }
        res.spearman = {
            a: {b: round(float(v), 4) for b, v in row.items() if v == v} for a, row in spear.to_dict().items()
        }
        pairs = []
        cols = list(spear.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                v = spear.iloc[i, j]
                if v == v:
                    pairs.append(
                        {
                            "a": cols[i],
                            "b": cols[j],
                            "spearman": round(float(v), 4),
                            "pearson": round(float(pear.iloc[i, j]), 4),
                        }
                    )
        pairs.sort(key=lambda p: -abs(p["spearman"]))
        res.top_pairs = pairs[:10]
    if target and target in df.columns and df[target].nunique() >= 2:
        from core.stats import association

        t_num = is_numeric(df[target]) and df[target].nunique() > 10
        assoc: list[dict[str, Any]] = []
        for c in num + _usable_categorical(df, prof):
            if c == target:
                continue
            a = association(df[c], df[target], t_num)
            assoc.append({"feature": c, "association": round(a, 4), "measure": _measure(df[c], t_num)})
        assoc.sort(key=lambda d: -float(d["association"]))
        res.target_associations = assoc[:10]
    res.charts, notes = select_charts(df, prof, target, res)
    res.notes += notes
    return res


def _measure(f: pd.Series, t_num: bool) -> str:
    f_num = is_numeric(f)
    if f_num and t_num:
        return "|Spearman|"
    if f_num or t_num:
        return "correlation ratio (eta)"
    return "Cramér's V"


def figure(df: pd.DataFrame, spec: ChartSpec, eda: EDAResult) -> go.Figure:
    from engines.eda_figures import build_figure

    return build_figure(df, spec, eda)
