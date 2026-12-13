from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "main.py")


def test_home_renders():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("InsightForge AI" in t.value for t in at.title)


def _page_script(page: str) -> None:
    import sys

    sys.path.insert(0, ".")
    import importlib

    importlib.import_module(f"app.views.{page}").render()


def _project_with_data(clean: bool = False) -> str:
    from core.cleaner import build_op
    from core.planner import plan_project
    from core.service import ProjectService
    from tests.conftest import SAMPLES

    svc = ProjectService()
    pid = svc.create_project("ui", plan_project("Customer churn prediction"))
    svc.upload(pid, (SAMPLES / "synthetic_churn_messy.csv").read_bytes(), "churn.csv")
    svc.set_target(pid, "churn")
    svc.mark_done(pid, "profiled")
    if clean:
        for _ in range(12):
            sugg = [s for s in svc.suggestions(pid) if s.kind != "outliers"]
            if not sugg:
                break
            svc.approve(pid, build_op(svc.working_frame(pid), sugg[0]))
        svc.finish_cleaning(pid)
    return pid


def run_page(page: str, pid: str | None) -> AppTest:
    at = AppTest.from_function(_page_script, args=(page,), default_timeout=120)
    if pid:
        at.session_state["project_id"] = pid
    return at.run()


@pytest.mark.parametrize("page", ["home", "new_project", "profiler", "cleaning", "history"])
def test_pages_render_without_project(page):
    at = run_page(page, None)
    assert not at.exception, at.exception


@pytest.mark.parametrize("page", ["profiler", "cleaning", "history"])
def test_pages_render_with_project(page):
    at = run_page(page, _project_with_data())
    assert not at.exception, at.exception


def test_cleaning_approve_button():
    pid = _project_with_data()
    at = run_page("cleaning", pid)
    approve = [b for b in at.button if b.label.startswith("✔ Approve")]
    assert approve
    approve[0].click().run()
    assert not at.exception
    from core.service import ProjectService

    assert len(ProjectService().approved_ops(pid)) == 1


def test_eda_and_insights_pages_run():
    pid = _project_with_data(clean=True)
    at = run_page("eda", pid)
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception, at.exception
    at2 = run_page("insights", pid)
    assert not at2.exception
    at2.button[0].click().run()
    assert not at2.exception, at2.exception
    texts = [m.value for m in at2.markdown] + [c.value for c in at2.caption]
    assert any("template" in t.lower() for t in texts)


def test_automl_page_trains():
    pid = _project_with_data(clean=True)
    at = run_page("automl", pid)
    assert not at.exception, at.exception
    train = next(b for b in at.button if b.label == "Train and compare")
    assert train.disabled  # leakage exclusions must be confirmed first
    next(c for c in at.checkbox if "confirm" in c.label).check().run()
    next(b for b in at.button if b.label == "Train and compare").click().run(timeout=300)
    assert not at.exception, at.exception
    assert any("Results" in h.value for h in at.subheader)


def test_reports_page_and_automatic_section():
    from core.service import ProjectService

    pid = _project_with_data(clean=False)
    ProjectService().db.update_project(pid, mode="automatic")
    at = run_page("profiler", pid)
    assert not at.exception, at.exception
    assert any("Automatic mode" in h.value for h in at.subheader)
    next(c for c in at.checkbox if c.label.startswith("I approve")).check().run()
    next(b for b in at.button if b.label == "Run automatic workflow").click().run(timeout=300)
    assert not at.exception, at.exception
    assert any("Done:" in s.value for s in at.success)
    at2 = run_page("reports", pid)
    assert not at2.exception
    labels = [b.label for b in at2.get("download_button")]
    assert "PDF report" in labels and "All artifacts (ZIP)" in labels
