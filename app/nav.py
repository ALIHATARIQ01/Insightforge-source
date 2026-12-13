"""Page registry (built once per session) so views can link to each other."""

from __future__ import annotations

from typing import Any

import streamlit as st

_SPEC = [
    ("home", "Home", "🏠"),
    ("new_project", "New Project", "🧭"),
    ("profiler", "Data Profiler", "📋"),
    ("cleaning", "Data Cleaning", "🧹"),
    ("eda", "Auto-EDA", "📊"),
    ("insights", "AI Insights", "💡"),
    ("automl", "AutoML Studio", "🤖"),
    ("reports", "Reports", "📄"),
    ("history", "Project History", "🗂️"),
]


def pages() -> dict[str, Any]:
    if "_pages" not in st.session_state:
        import importlib

        out = {}
        for key, title, icon in _SPEC:
            mod = importlib.import_module(f"app.views.{key}")
            out[key] = st.Page(
                mod.render, title=title, icon=icon, url_path=key.replace("_", "-"), default=key == "home"
            )
        st.session_state["_pages"] = out
    return dict(st.session_state["_pages"])


def link(key: str, label: str | None = None) -> None:
    p = pages()[key]
    st.page_link(p, label=label or p.title, icon=p.icon)


def go(key: str) -> None:
    st.switch_page(pages()[key])
