"""Home page."""

from __future__ import annotations

import streamlit as st

from app.nav import go
from app.ui import current_project_id, get_service, stepper


def render() -> None:
    st.title("InsightForge AI")
    st.subheader("From Project Idea to Data Science Insights")
    st.markdown(
        """
Describe a project, bring a dataset, and InsightForge walks you through a transparent workflow:

1. **Plan** the analysis from your topic (English, Urdu or Roman Urdu).
2. **Load and profile** a CSV/XLSX file; nothing leaves your machine by default.
3. **Clean** with suggestions you approve or reject, with undo, and a Python script that reproduces it.
4. **Explore** with automated EDA, then read **evidence-checked insights** (every number is verified).
5. **Model** with honest comparisons against a baseline and a leakage guard.
6. **Report**: a PDF plus the cleaned data, script, metrics and charts.
"""
    )
    svc = get_service()
    pid = current_project_id()
    proj = svc.db.get_project(pid) if pid else None
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Start a new project", type="primary"):
            go("new_project")
    with c2:
        st.metric("Saved projects", len(svc.db.list_projects()))
    if proj:
        st.markdown(f"#### Continue: {proj['name']}")
        stepper(proj)
    s = svc.settings
    st.caption(
        f"Mode: {'LLM (' + ', '.join(p.name + ':' + p.model for p in s.providers) + ')' if s.llm_enabled else 'no-LLM / demo: rule-based planner and template insights'} · "
        f"upload limit {s.max_upload_mb} MB · analysis row cap {s.max_analysis_rows:,} · seed {s.random_seed}"
    )
