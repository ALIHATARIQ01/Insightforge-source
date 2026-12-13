"""Shared Streamlit helpers: service access, current project, stepper."""

from __future__ import annotations

from typing import Any

import streamlit as st

from core import workflow
from core.service import ProjectService


@st.cache_resource
def get_service() -> ProjectService:
    from engines.llm import build_llm  # local import keeps startup light

    return ProjectService(llm=build_llm())


def current_project_id() -> str | None:
    pid = st.session_state.get("project_id") or st.query_params.get("project")
    if pid and get_service().db.get_project(str(pid)):
        st.session_state["project_id"] = str(pid)
        return str(pid)
    return None


def set_current_project(pid: str | None) -> None:
    if pid:
        st.session_state["project_id"] = pid
        st.query_params["project"] = pid
    else:
        st.session_state.pop("project_id", None)
        st.query_params.clear()


def require_project() -> dict[str, Any] | None:
    pid = current_project_id()
    if not pid:
        st.info("No project selected. Create one on **New Project** or open one from **Project History**.")
        return None
    return get_service().db.get_project(pid)


def require_dataset(pid: str) -> bool:
    if get_service().dataset(pid) is None:
        st.info("This project has no dataset yet. Upload one on the **Data Profiler** page.")
        return False
    return True


def stepper(project: dict[str, Any]) -> None:
    done = project["stages_done"]
    cur = workflow.current_stage(done)
    parts = []
    for s in workflow.STAGES:
        if s in done:
            parts.append(f"✅ {workflow.LABELS[s]}")
        elif s == cur:
            parts.append(f"▶️ **{workflow.LABELS[s]}** (next)")
        else:
            parts.append(f"○ {workflow.LABELS[s]}")
    st.caption(" → ".join(parts))


def page_header(title: str, project: dict[str, Any] | None) -> None:
    st.title(title)
    if project:
        st.caption(f"Project: **{project['name']}** · mode: {project['mode']}")
        stepper(project)


def apply_theme() -> None:
    from engines.theme import APP_CSS

    st.markdown(APP_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    from html import escape

    st.markdown(
        f'<div class="if-hero"><h2>{escape(title)}</h2><p>{escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def kpis(items: list[tuple[str, str, str]]) -> None:
    """Stat tiles: (label, value, sub-text)."""
    from html import escape

    cells = "".join(
        f'<div class="if-kpi"><div class="lbl">{escape(a)}</div><div class="val">{escape(b)}</div><div class="sub">{escape(c)}</div></div>'
        for a, b, c in items
    )
    st.markdown(f'<div class="if-kpis">{cells}</div>', unsafe_allow_html=True)
