"""AutoML Studio page: target checks, leakage guard confirmation, training with progress/cancel, results."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui import get_service, page_header, require_dataset, require_project
from engines.automl import AutoMLConfig, AutoMLResult, leakage_guard, validate_target


def _results(res: AutoMLResult) -> None:
    pm = res.primary_metric
    st.subheader("Results")
    (st.success if res.clear_winner and res.beats_baseline else st.warning)(res.recommendation)
    for w in res.warnings:
        st.caption("⚠️ " + w)
    rows = []
    for m in res.models:
        row: dict[str, object] = {
            "model": m.name,
            "status": m.status,
            "folds": m.folds_done,
            "time (s)": m.fit_seconds,
        }
        for k, v in m.cv.items():
            row[f"CV {k}"] = f"{v['mean']:.4f} ± {v['std']:.4f}"
        for hk, hv in m.holdout.items():
            row[f"test {hk}"] = round(hv, 4)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        f"Primary metric: {pm.upper()} ({'higher' if res.higher_is_better else 'lower'} is better). CV = mean ± standard deviation over "
        f"{res.reproducibility.get('cv', '')} on {res.n_train} training rows; test = held-out {res.n_test} rows. Seed {res.config.seed}."
    )
    failed = [m for m in res.models if m.message]
    for m in failed:
        st.caption(f"{m.name}: {m.message}")
    c1, c2 = st.columns(2)
    with c1:
        if res.importance:
            imp = pd.DataFrame(res.importance[:15])
            fig = px.bar(
                imp,
                x="mean",
                y="feature",
                orientation="h",
                error_x="std",
                title=f"Permutation importance ({res.recommended}, test set)",
            )
            fig.update_layout(yaxis={"autorange": "reversed"}, height=420)
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Importance = drop in score when a feature is shuffled. It describes how the model uses features, not causal effects."
            )
    with c2:
        if res.confusion:
            fig = px.imshow(
                res.confusion,
                x=res.labels,
                y=res.labels,
                text_auto=True,
                labels={"x": "predicted", "y": "actual"},
                title="Confusion matrix (test set)",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig, width="stretch")
    if res.local_explanations:
        with st.expander("Local examples (first test rows)"):
            for ex in res.local_explanations:
                st.markdown(f"Row {ex['row']}: prediction **{ex['prediction']}** (score {ex['score']})")
                st.dataframe(pd.DataFrame(ex["effects"]), hide_index=True)
            st.caption(
                "Effect = change in score when the feature is replaced by a typical training value. Approximate and not causal."
            )
    with st.expander("Feature handling and reproducibility"):
        st.json(
            {
                "feature_handling": res.feature_handling,
                "excluded": res.config.exclude,
                "reproducibility": res.reproducibility,
            }
        )


def render() -> None:
    proj = require_project()
    page_header("AutoML Studio", proj)
    if proj is None or not require_dataset(proj["id"]):
        return
    pid = proj["id"]
    svc = get_service()
    if "cleaned" not in proj["stages_done"]:
        st.info("Finish **Data Cleaning** first.")
        return
    target = proj.get("target")
    if not target:
        st.info("No target column confirmed. Choose one on **Data Profiler** to train models.")
        return
    df, sampled = svc.modelling_df(pid)
    if target not in df.columns:
        st.error(f"Target '{target}' is no longer in the cleaned data (was it dropped during cleaning?).")
        return
    st.caption(
        "Modelling uses the cleaned data **without** learned cleaning statistics (imputation values, outlier clipping): "
        "imputation, scaling and encoding are re-fitted inside the pipeline on training folds only."
    )
    chk0 = validate_target(df, target)
    ptype = st.radio(
        "Problem type",
        ["classification", "regression"],
        index=0 if chk0.problem_type == "classification" else 1,
        horizontal=True,
    )
    chk = validate_target(df, target, ptype)  # type: ignore[arg-type]
    for e in chk.errors:
        st.error(e)
    for w in chk.warnings:
        st.warning(w)
    if not chk.ok:
        return
    st.subheader("Leakage guard")
    flags = leakage_guard(df, target, ptype)  # type: ignore[arg-type]
    exclude: list[str] = []
    if flags:
        st.markdown("These columns look like identifiers or leak the target. Excluding them is recommended:")
        for f in flags:
            if st.checkbox(f"Exclude **{f.column}**: {f.reason}", value=True, key=f"lk_{f.column}"):
                exclude.append(f.column)
    else:
        st.caption("No ID-like or leaking columns detected.")
    others = [c for c in df.columns if c != target and c not in [f.column for f in flags]]
    exclude += st.multiselect("Exclude other columns (optional)", others)
    confirmed = st.checkbox("I confirm the feature exclusions above", value=not flags)
    with st.expander("Settings"):
        c1, c2, c3 = st.columns(3)
        split: str = "random"
        time_col = None
        if chk.datetime_columns:
            split = c1.radio(
                "Split",
                ["random", "time"],
                format_func=lambda s: {"random": "Random (stratified)", "time": "Time-based"}[s],
            )
            if split == "time":
                time_col = c1.selectbox("Time column", chk.datetime_columns)
        class_weight = c2.checkbox(
            "Class weights (balanced)", value=chk.imbalanced, disabled=ptype != "classification"
        )
        log_target = c2.checkbox("Log-transform target", value=False, disabled=not chk.offer_log_transform)
        limit = c3.number_input("Time limit per model (s)", 10, 600, 60)
        seed = c3.number_input("Random seed", 0, 10_000, svc.settings.random_seed)
    if sampled:
        st.caption(f"Training uses a random sample of {len(df):,} rows (row cap).")
    cfg = AutoMLConfig.model_validate(
        {
            "target": target,
            "problem_type": ptype,
            "exclude": exclude,
            "split": split,
            "time_column": time_col,
            "seed": int(seed),
            "class_weight": bool(class_weight),
            "log_target": bool(log_target),
            "time_limit_per_model": float(limit),
        }
    )
    st.caption(
        "Models: baseline (Dummy), linear (Logistic/Ridge), Decision Tree, Random Forest, Gradient Boosting (histogram-based). CPU only."
    )
    b1, b2 = st.columns([1, 4])
    go = b1.button("Train and compare", type="primary", disabled=not confirmed)
    b2.button("Cancel training", help="Stops the running training between folds (the page reruns).")
    if go:
        bar = st.progress(0.0, text="Starting…")

        def progress(frac: float, msg: str) -> bool:
            bar.progress(frac, text=msg)
            return True

        try:
            svc.run_automl(pid, cfg, progress)
        except ValueError as e:
            st.error(str(e))
        bar.empty()
    res = svc.latest_automl(pid)
    if res is not None:
        _results(res)
