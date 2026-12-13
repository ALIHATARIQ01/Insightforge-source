"""Reports page: build the PDF and download every artifact."""

from __future__ import annotations

import streamlit as st

from app.ui import get_service, page_header, require_dataset, require_project

LABELS = {
    "pdf": ("PDF report", "application/pdf"),
    "bundle": ("All artifacts (ZIP)", "application/zip"),
    "cleaned_csv": ("Cleaned dataset (CSV, UTF-8 BOM)", "text/csv"),
    "script": ("Python cleaning script", "text/x-python"),
    "model_csv": ("Model evaluation (CSV)", "text/csv"),
    "model_json": ("Model evaluation (JSON)", "application/json"),
}


def render() -> None:
    proj = require_project()
    page_header("Reports", proj)
    if proj is None or not require_dataset(proj["id"]):
        return
    pid = proj["id"]
    svc = get_service()
    if "cleaned" not in proj["stages_done"]:
        st.info(
            "Finish **Data Cleaning** first. The report covers whatever later stages (EDA, insights, models) you have run."
        )
        return
    missing = [s for s in ("eda", "insights", "modeled") if s not in proj["stages_done"]]
    if missing:
        st.caption("Not yet run (their sections will say so in the report): " + ", ".join(missing))
    if st.button("Generate report and artifacts", type="primary"):
        with st.spinner("Rendering charts, verifying the cleaning script and building the PDF…"):
            svc.build_report(pid)
    files = svc.latest_report_files(pid)
    if not files:
        st.caption("No report generated yet.")
        return
    st.subheader("Downloads")
    for key, (label, mime) in LABELS.items():
        if key in files:
            st.download_button(label, files[key].read_bytes(), files[key].name, mime, key=f"dl_{key}")
    charts = sorted((k, p) for k, p in files.items() if k.startswith("chart_"))
    if charts:
        st.markdown("**Charts (PNG)**")
        cols = st.columns(3)
        for i, (k, p) in enumerate(charts):
            with cols[i % 3]:
                st.image(str(p), caption=p.name)
                st.download_button(f"Download {p.name}", p.read_bytes(), p.name, "image/png", key=f"dl_{k}")
