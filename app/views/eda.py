"""Auto-EDA page: KPI tiles, sectioned chart gallery in the Forge theme."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui import apply_theme, get_service, hero, kpis, page_header, require_dataset, require_project
from engines.eda import figure

SECTIONS = [
    ("overview", "🧭 Overview"),
    ("distributions", "📈 Distributions"),
    ("categories", "🧩 Categories"),
    ("relationships", "🔗 Relationships"),
    ("target", "🎯 Target"),
    ("quality", "🧪 Data quality"),
    ("time", "🕒 Time"),
]


def render() -> None:
    apply_theme()
    proj = require_project()
    page_header("Auto-EDA", proj)
    if proj is None or not require_dataset(proj["id"]):
        return
    pid = proj["id"]
    svc = get_service()
    if "cleaned" not in proj["stages_done"]:
        st.info("Finish **Data Cleaning** first (you can approve zero steps and mark it complete).")
        return
    eda = svc.latest_eda(pid)
    if st.button("Run automated EDA" if eda is None else "Re-run EDA", type="primary"):
        with st.spinner("Computing statistics and choosing charts…"):
            eda = svc.run_eda(pid)
    if eda is None:
        st.caption("EDA has not been run for the current cleaned dataset.")
        return
    df, _ = svc.analysis_df(pid)
    hero(
        "Exploring your data",
        f"{len(eda.charts)} charts chosen automatically from column types, cardinality and size.",
    )
    n_num, n_cat = len(eda.numeric_summary), len(eda.categorical_summary)
    total_missing = sum(df.isna().sum())
    top = eda.top_pairs[0] if eda.top_pairs else None
    kpis(
        [
            ("Rows analysed", f"{eda.n_rows:,}", "after cleaning"),
            ("Columns", str(eda.n_cols), f"{n_num} numeric · {n_cat} categorical"),
            ("Missing cells", f"{total_missing:,}", f"{len(eda.missing)} column(s) affected"),
            ("Outlier values", f"{sum(eda.outliers.values()):,}", "outside 1.5×IQR"),
            (
                "Strongest pair",
                f"{top['spearman']:+.2f}" if top else "—",
                f"{top['a']} × {top['b']}" if top else "needs 2 numeric columns",
            ),
        ]
    )
    for n in eda.notes:
        st.caption("ℹ️ " + n)
    present = [(k, lbl) for k, lbl in SECTIONS if any(s.section == k for s in eda.charts) or k == "overview"]
    tabs = st.tabs([lbl for _, lbl in present])
    for (key, _), tab in zip(present, tabs, strict=True):
        with tab:
            if key == "overview":
                if eda.numeric_summary:
                    st.markdown("**Numeric summary**")
                    st.dataframe(pd.DataFrame(eda.numeric_summary).T.round(3), width="stretch")
                if eda.categorical_summary:
                    st.markdown("**Categorical summary**")
                    st.dataframe(pd.DataFrame(eda.categorical_summary).T, width="stretch")
            if key == "relationships":
                st.caption(
                    "Pearson = linear association; Spearman = rank (monotonic) association, robust to outliers. Correlation is not causation."
                )
                if eda.top_pairs:
                    with st.expander("Top related pairs (table)"):
                        st.dataframe(pd.DataFrame(eda.top_pairs), hide_index=True)
            if key == "target" and eda.target_associations:
                with st.expander("Association with the target (table)"):
                    st.dataframe(pd.DataFrame(eda.target_associations), hide_index=True)
            specs = [s for s in eda.charts if s.section == key]
            wide = {
                "type_treemap",
                "ridgeline",
                "heatmap",
                "splom",
                "parallel_categories",
                "missing_matrix",
                "sunburst",
                "radar",
            }
            half = [s for s in specs if s.kind not in wide]
            for i, spec in enumerate([s for s in specs if s.kind in wide]):
                _draw(df, spec, eda, f"w_{key}_{i}")
            cols = st.columns(2)
            for i, spec in enumerate(half):
                with cols[i % 2]:
                    _draw(df, spec, eda, f"h_{key}_{i}")


def _draw(df: pd.DataFrame, spec, eda, key: str) -> None:  # type: ignore[no-untyped-def]
    with st.container(border=True):
        try:
            st.plotly_chart(figure(df, spec, eda), width="stretch", key=key, theme=None)
        except Exception as e:  # a chart must never crash the page
            st.warning(f"Could not draw '{spec.title}': {str(e)[:160]}")
        if spec.note:
            st.caption(spec.note)
