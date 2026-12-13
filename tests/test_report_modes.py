from __future__ import annotations

import re
import zipfile

import pandas as pd
import pytest

from core.planner import plan_project
from engines.automl import leakage_guard
from reports.pdf import build_pdf
from tests.conftest import SAMPLES


def _pages(path) -> int:
    return len(re.findall(rb"/Type /Page[^s]", path.read_bytes()))


def test_pdf_minimal_context_does_not_crash(tmp_path):
    out = build_pdf({"project": {"name": "Empty", "topic": "گاہک", "plan": None}}, tmp_path / "r.pdf")
    assert out.read_bytes().startswith(b"%PDF") and _pages(out) >= 1


def _project(svc, sample="synthetic_churn_messy.csv", target="churn", mode="guided"):
    pid = svc.create_project("r", plan_project("Customer churn prediction"), mode)
    svc.upload(pid, (SAMPLES / sample).read_bytes(), sample)
    svc.set_target(pid, target)
    svc.mark_done(pid, "profiled")
    return pid


def test_report_after_cleaning_only(svc):
    pid = _project(svc)
    svc.finish_cleaning(pid)
    files = svc.build_report(pid)
    assert files["pdf"].read_bytes().startswith(b"%PDF")
    assert files["cleaned_csv"].exists() and files["script"].exists()
    assert "model_csv" not in files
    assert "reported" in svc.db.get_project(pid)["stages_done"]


def test_automatic_mode_end_to_end(svc):
    pid = _project(svc, mode="automatic")
    df, _ = svc.modelling_df(pid)
    exclude = [f.column for f in leakage_guard(df, "churn", "classification")]
    assert set(exclude) == {"customer_id", "churn_reason_code"}
    seen = []
    log = svc.run_automatic(pid, exclude, lambda f, m: seen.append((f, m)))
    p = svc.db.get_project(pid)
    assert {"cleaned", "eda", "insights", "modeled", "reported"} <= set(p["stages_done"])
    assert any("duplicate" in a for a in log["approved"])
    assert any(
        "Fill" in s or "outlier" in s.lower() for s in log["skipped"]
    )  # learned/judgement steps are not auto-approved
    assert seen[-1] == (1.0, "Done")
    files = svc.latest_report_files(pid)
    for k in ("pdf", "cleaned_csv", "script", "model_csv", "model_json", "bundle"):
        assert k in files and files[k].stat().st_size > 0
    assert _pages(files["pdf"]) >= 3
    names = zipfile.ZipFile(files["bundle"]).namelist()
    assert "report.pdf" in names and any(n.startswith("charts/") and n.endswith(".png") for n in names)
    res = pd.read_csv(files["model_csv"])
    assert "Baseline" in set(res["model"]) and "cv_f1_mean" in res.columns
    am = svc.latest_automl(pid)
    assert am is not None and set(am.config.exclude) == set(exclude)
    # insights now include model facts, still number-checked
    rep, facts = svc.latest_insights(pid)
    from engines.insight import verify

    assert not verify(rep.insights, facts)
    # artifacts registered and removed with the project
    assert svc.db.artifacts(pid)
    d = svc.db.project_dir(pid)
    svc.db.delete_project(pid)
    assert not d.exists() and svc.db.artifacts(pid) == []


def test_automatic_requires_confirmation(svc):
    pid = svc.create_project("x", plan_project("Customer churn prediction"), "automatic")
    svc.upload(pid, (SAMPLES / "iris.csv").read_bytes(), "iris.csv")
    with pytest.raises(ValueError, match="Confirm"):
        svc.run_automatic(pid)
