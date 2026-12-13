"""Data Cleaning page: suggest -> preview -> approve/reject, history with undo/redo, exports."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from app.ui import get_service, page_header, require_dataset, require_project
from core.cleaner import Suggestion, build_op, preview
from core.exporter import neutralize_formulas, to_csv_bytes, to_xlsx_bytes


def _suggestion_card(pid: str, i: int, s: Suggestion, df: pd.DataFrame) -> None:
    svc = get_service()
    with st.container(border=True):
        st.markdown(f"**{s.title}**")
        st.caption(s.explanation)
        choices: dict[str, Any] = {}
        if s.options:
            cols = st.columns(len(s.options))
            for (k, opts), col in zip(s.options.items(), cols, strict=True):
                default = s.choices.get(k, opts[0])
                choices[k] = col.selectbox(
                    k,
                    opts,
                    index=opts.index(default) if default in opts else 0,
                    key=f"opt_{i}_{k}_{s.column}",
                )
            if choices.get("strategy") == "constant":
                choices["constant"] = st.text_input("Constant value", key=f"const_{i}_{s.column}")
        try:
            op = build_op(df, s, choices)
        except ValueError as e:
            st.error(str(e))
            return
        pv = preview(df, op)
        c1, c2 = st.columns(2)
        c1.caption(
            f"Rows {pv['rows_before']:,} → {pv['rows_after']:,} · columns {pv['cols_before']} → {pv['cols_after']} · missing cells {pv['missing_before']:,} → {pv['missing_after']:,}"
        )
        if "column_before" in pv:
            c2.caption(f"Column before: {pv['column_before']}  \nafter: {pv.get('column_after', 'dropped')}")
        if pv["warning"]:
            st.warning(pv["warning"])
        if op.learned:
            st.caption(
                "ℹ️ Learned statistic: for modelling this step is skipped and re-fitted inside the ML pipeline on training folds only."
            )
        b1, b2, _ = st.columns([1, 1, 4])
        if b1.button("✔ Approve", key=f"ap_{i}_{s.kind}_{s.column}", type="primary"):
            svc.approve(pid, op)
            st.rerun()
        if b2.button("✖ Reject", key=f"rj_{i}_{s.kind}_{s.column}"):
            svc.reject(pid, op)
            st.rerun()


def render() -> None:
    proj = require_project()
    page_header("Data Cleaning", proj)
    if proj is None or not require_dataset(proj["id"]):
        return
    pid = proj["id"]
    svc = get_service()
    if "profiled" not in proj["stages_done"]:
        st.info("Confirm the dataset and target on **Data Profiler** first.")
        return
    st.info(
        "The original file is never modified. Each approved step is recorded in order and exported as a Python "
        "script; replaying it on the original file reproduces the cleaned dataset exactly."
    )
    df = svc.working_frame(pid)
    st.markdown(
        f"Working dataset: **{len(df):,} rows × {df.shape[1]} columns** after {len(svc.approved_ops(pid))} approved step(s)."
    )

    st.subheader("Suggested fixes")
    suggestions = svc.suggestions(pid)
    if not suggestions:
        st.success("No further issues detected.")
    for i, s in enumerate(suggestions[:15]):
        _suggestion_card(pid, i, s, df)
    if len(suggestions) > 15:
        st.caption(f"{len(suggestions) - 15} more suggestions appear after you handle these.")

    st.subheader("History")
    hist = svc.history(pid)
    if hist:
        st.dataframe(
            pd.DataFrame([{"#": h["position"], "status": h["status"], "step": h["title"]} for h in hist]),
            hide_index=True,
            width="stretch",
        )
    else:
        st.caption("No steps yet.")
    c1, c2, c3 = st.columns(3)
    if c1.button("↶ Undo last approved step", disabled=not svc.approved_ops(pid)):
        svc.undo(pid)
        st.rerun()
    if c2.button("↷ Redo", disabled=not svc.can_redo(pid)):
        svc.redo(pid)
        st.rerun()
    if c3.button("Mark cleaning complete", type="primary"):
        svc.finish_cleaning(pid)
        st.success("Cleaning stage completed. Continue to **Auto-EDA** or **AutoML Studio**.")
        st.rerun()

    st.subheader("Export")
    bom = st.checkbox("UTF-8 with BOM (recommended for Excel and Urdu text)", value=True)
    _, n_formula = neutralize_formulas(df)
    if n_formula:
        st.caption(
            f"{n_formula} text cell(s) starting with = + - @ are prefixed with ' to prevent spreadsheet formula injection."
        )
    e1, e2, e3 = st.columns(3)
    e1.download_button("Cleaned CSV", to_csv_bytes(df, bom=bom), "cleaned.csv", "text/csv")
    e2.download_button("Cleaned XLSX", to_xlsx_bytes(df), "cleaned.xlsx")
    e3.download_button(
        "Python cleaning script", svc.cleaning_script(pid).encode(), "clean_data.py", "text/x-python"
    )
    if st.button("Verify script by replaying it on the original file"):
        with st.spinner("Replaying…"):
            ok, msg = svc.verify_script(pid)
        (st.success if ok else st.error)(("✅ " if ok else "❌ ") + msg)
