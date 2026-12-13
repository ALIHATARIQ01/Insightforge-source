"""New Project page: topic -> plan -> create project."""

from __future__ import annotations

import streamlit as st

from app.nav import go
from app.ui import get_service, set_current_project
from core.schemas import PlannerResult


def _show_plan(res: PlannerResult) -> None:
    assert res.plan is not None
    p = res.plan
    st.success(
        f"Plan ready (source: {'LLM ' + res.llm_provider + ':' + res.llm_model if res.source == 'llm' else 'rule-based templates'})."
    )
    if res.language != "english":
        st.caption(
            f"Detected language: {res.language.replace('_', ' ')}. English rendering used internally: “{res.english_topic}”"
        )
        if res.source == "rules":
            st.caption(
                "Offline mode translates keywords only (small glossary); configure an LLM for full translation."
            )
    st.markdown(f"**Objective:** {p.objective}")
    st.markdown(f"**Problem type:** {p.problem_type}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**Suggested dataset characteristics**\n" + "\n".join(f"- {x}" for x in p.dataset_characteristics)
        )
        st.markdown("**Suggested metrics**\n" + "\n".join(f"- {x}" for x in p.metrics))
    with c2:
        st.markdown("**Candidate columns**: " + (", ".join(p.candidate_columns) or "—"))
        st.markdown(
            "**Candidate targets** (confirmed after upload): " + (", ".join(p.candidate_targets) or "—")
        )
        st.markdown("**Analysis plan**\n" + "\n".join(f"{i + 1}. {x}" for i, x in enumerate(p.analysis_plan)))


def render() -> None:
    st.title("New Project")
    svc = get_service()
    topic = st.text_area(
        "What is your project about?",
        placeholder="e.g. Customer churn prediction · گاہک چھوڑنے کی پیشگوئی · gahak chorna prediction",
        max_chars=1000,
    )
    mode = st.radio(
        "Workflow mode",
        ["guided", "automatic"],
        format_func=lambda m: {
            "guided": "Guided: approve each key stage yourself",
            "automatic": "Automatic: after you approve the dataset and target, run the planned workflow",
        }[m],
    )
    if st.button("Plan my project", type="primary", disabled=not topic.strip()):
        with st.spinner("Planning…"):
            st.session_state["plan_result"] = svc.plan(topic)
    res: PlannerResult | None = st.session_state.get("plan_result")
    if res is None:
        return
    if res.status == "declined":
        st.error(res.message)
        return
    if res.status == "clarify":
        st.warning(res.message)
        st.markdown("Try one of these narrower topics:")
        for s in res.suggestions:
            st.markdown(f"- {s}")
        return
    _show_plan(res)
    name = st.text_input("Project name", value=(res.english_topic or res.original_topic)[:60])
    if st.button("Create project and continue to data upload", type="primary"):
        pid = svc.create_project(name, res, mode)
        set_current_project(pid)
        st.session_state.pop("plan_result", None)
        go("profiler")
