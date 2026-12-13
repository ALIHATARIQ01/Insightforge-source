"""AI Insights page: evidence-checked explanations of the facts pack."""

from __future__ import annotations

import json

import streamlit as st

from app.ui import apply_theme, get_service, hero, page_header, require_dataset, require_project

HINTS = {
    "no_llm": "Add an LLM to `.env` (for a local Ollama: `OLLAMA_MODEL=llama3.2:3b` and `LLM_PROVIDERS=ollama`) and restart the app.",
    "llm_unavailable": (
        "Every provider failed. 'cannot connect' means the server is not running (for Ollama run `ollama serve`); "
        "HTTP 401/403 means a wrong API key; HTTP 404 usually means a wrong model name or base URL; "
        "a timeout on Ollama means the model is too slow: raise OLLAMA_TIMEOUT_SECONDS or use a smaller model."
    ),
    "invalid_json": "The model did not return valid JSON. Small local models struggle with this; keep OLLAMA_JSON_MODE=true or try another model.",
    "budget": "The per-run LLM call/token budget was reached. Raise LLM_MAX_CALLS_PER_RUN or LLM_MAX_TOKENS_PER_RUN.",
    "failed_number_check": (
        "The LLM answered, but it wrote numbers that are not in the computed facts, 3 times in a row, so its text was rejected. "
        "This is the evidence check working. Larger models fail it less often."
    ),
}
REASONS = {
    "no_llm": "No LLM configured",
    "llm_unavailable": "LLM unavailable / connection or API error",
    "invalid_json": "LLM returned invalid JSON",
    "budget": "LLM budget reached",
    "failed_number_check": "LLM text failed the number check",
}


def render() -> None:
    apply_theme()
    proj = require_project()
    page_header("AI Insights", proj)
    if proj is None or not require_dataset(proj["id"]):
        return
    pid = proj["id"]
    svc = get_service()
    if "eda" not in proj["stages_done"]:
        st.info("Run **Auto-EDA** first; insights explain its computed results.")
        return
    llm_on = svc.llm is not None
    st.markdown(
        "Insights explain a **facts pack** computed from your data. "
        + (
            "An LLM writes the explanation; every number it states is checked against the facts and rejected if it cannot be found."
            if llm_on
            else "No LLM is configured, so insights are template sentences generated directly from the facts."
        )
    )
    send_sample = False
    if llm_on:
        st.caption(
            "Privacy: by default only column names and aggregate statistics are sent to the LLM provider, never raw rows."
        )
        send_sample = st.checkbox(
            "Also send 5 random raw rows to the LLM provider (opt-in). These rows leave your machine and go to: "
            + ", ".join(f"{p.label} at {p.base_url}" for p in svc.settings.providers)
        )
        if st.button("Test LLM connection"):
            with st.spinner("Contacting the provider…"):
                ok, msg = svc.test_llm()
            (st.success if ok else st.error)(msg)
    if st.button("Generate insights", type="primary"):
        with st.spinner("Generating and verifying…"):
            svc.run_insights(pid, send_sample=send_sample)
    got = svc.latest_insights(pid)
    if got is None:
        return
    rep, facts = got
    from html import escape

    from engines.chat import SUGGESTED, answer_question
    from engines.theme import KIND_STYLE

    src = (
        f"LLM · {rep.provider} ({rep.model}) · numbers verified"
        if rep.source == "llm"
        else "Template sentences from computed facts"
    )
    hero("What the data says", src)
    if rep.fallback_reason:
        st.warning(f"**Why templates were used: {REASONS[rep.fallback_reason]}.** {rep.fallback_detail}")
        st.caption(HINTS[rep.fallback_reason])
    feed, chat = st.tabs(["💡 Insight feed", "💬 Ask your data"])
    with feed:
        kinds = sorted({i.kind for i in rep.insights})
        pick = st.multiselect(
            "Show", kinds, default=kinds, format_func=lambda k: f"{KIND_STYLE[k][0]} {KIND_STYLE[k][1]}"
        )
        for ins in [i for i in rep.insights if i.kind in pick]:
            icon, label, color = KIND_STYLE.get(ins.kind, KIND_STYLE["finding"])
            chips = "".join(f'<span class="if-chip">evidence {escape(f)}</span>' for f in ins.fact_ids)
            st.markdown(
                f'<div class="if-card" style="--accent:{color}"><div class="kind">{icon} {label}</div>'
                f'<div class="ttl">{escape(ins.title)}</div><div class="txt">{escape(ins.text)}</div>{chips}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("#### ⚠️ Limitations")
        for lim in rep.limitations:
            st.markdown(f"- {lim}")
        with st.expander("Facts pack (the evidence)"):
            st.json(facts.model_dump())
        if rep.rejected:
            with st.expander(f"Rejected LLM attempts ({len(rep.rejected)})"):
                st.code(json.dumps(rep.rejected, indent=2)[:4000])
        st.caption(f"Attempts: {rep.attempts} · raw sample sent: {'yes' if rep.sent_sample else 'no'}")
    with chat:
        st.caption(
            "Answers come only from the computed facts above. With an LLM, every number in an answer is checked; otherwise the matching facts are shown."
        )
        key = f"chat_{pid}"
        history: list[dict[str, str]] = st.session_state.setdefault(key, [])
        cols = st.columns(len(SUGGESTED))
        asked = None
        for c, q in zip(cols, SUGGESTED, strict=True):
            if c.button(q, key=f"sugg_{q}"):
                asked = q
        typed = st.chat_input("Ask about your data…")
        question = typed or asked
        if question:
            with st.spinner("Thinking…"):
                ans = answer_question(question, facts, svc.llm)
            history.append({"role": "user", "content": question})
            history.append(
                {
                    "role": "assistant",
                    "content": ans.answer,
                    "note": ans.note + (f" · evidence: {', '.join(ans.fact_ids)}" if ans.fact_ids else ""),
                }
            )
        for m in history:
            with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🔥"):
                st.markdown(m["content"])
                if m.get("note"):
                    st.caption(m["note"])
        if history and st.button("Clear chat"):
            st.session_state[key] = []
            st.rerun()
