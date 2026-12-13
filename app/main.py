"""InsightForge AI — Streamlit entry point: `streamlit run app/main.py`."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.nav import pages  # noqa: E402

st.set_page_config(page_title="InsightForge AI", page_icon="🔎", layout="wide")

nav = st.navigation(list(pages().values()))
from app.ui import apply_theme  # noqa: E402

apply_theme()
with st.sidebar:
    from app.ui import current_project_id, get_service

    svc = get_service()
    pid = current_project_id()
    proj = svc.db.get_project(pid) if pid else None
    st.markdown("### InsightForge AI")
    st.caption("From Project Idea to Data Science Insights")
    if proj:
        st.markdown(f"**Current project:** {proj['name']}")
        mode = st.radio(
            "Workflow mode",
            ["guided", "automatic"],
            index=0 if proj["mode"] == "guided" else 1,
            horizontal=True,
        )
        if mode != proj["mode"]:
            svc.db.update_project(proj["id"], mode=mode)
            st.rerun()
    else:
        st.caption("No project selected")
    llm_state = "LLM: " + (
        ", ".join(p.name for p in svc.settings.providers)
        if svc.settings.llm_enabled
        else "off (template mode)"
    )
    st.caption(llm_state)
nav.run()
