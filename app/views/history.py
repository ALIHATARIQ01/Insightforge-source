"""Project History page: open, inspect and delete projects."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app.nav import go
from app.ui import current_project_id, get_service, set_current_project, stepper


def render() -> None:
    st.title("Project History")
    svc = get_service()
    projects = svc.db.list_projects()
    if not projects:
        st.info("No projects yet. Start one on **New Project**.")
        return
    cur = current_project_id()
    for p in projects:
        full = svc.db.get_project(p["id"])
        assert full is not None
        with st.container(border=True):
            c1, c2, c3 = st.columns([5, 1, 1])
            with c1:
                st.markdown(f"**{p['name']}**{'  ·  (current)' if p['id'] == cur else ''}")
                st.caption(f"Topic: {p['topic'][:120]} · mode {p['mode']} · updated {p['updated_at']}")
                stepper(full)
            with c2:
                if st.button("Open", key=f"open_{p['id']}"):
                    set_current_project(p["id"])
                    go("profiler")
            with c3:
                confirm = st.checkbox("Confirm", key=f"conf_{p['id']}", help="Tick to enable deletion")
                if st.button("Delete", key=f"del_{p['id']}", disabled=not confirm):
                    svc.db.delete_project(p["id"])
                    if p["id"] == cur:
                        set_current_project(None)
                    st.rerun()
            runs = svc.db.runs(p["id"])
            if runs:
                with st.expander(f"Runs ({len(runs)})"):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "kind": r["kind"],
                                    "status": r["status"],
                                    "created": r["created_at"],
                                    "meta": json.dumps(json.loads(r["meta_json"]))[:120],
                                }
                                for r in runs
                            ]
                        ),
                        hide_index=True,
                    )
