from __future__ import annotations

import pytest

from core import workflow
from core.planner import plan_project
from tests.conftest import SAMPLES


def test_migrations_idempotent(db):
    assert db.migrate() == 1
    assert db.migrate() == 1
    tables = {r["name"] for r in db.query("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"projects", "datasets", "cleaning_steps", "runs", "artifacts", "settings"} <= tables


def test_state_machine():
    done = workflow.complete("planned", [])
    with pytest.raises(workflow.TransitionError):
        workflow.complete("cleaned", done)
    done = workflow.complete("data_loaded", done)
    done = workflow.complete("profiled", done)
    done = workflow.complete("cleaned", done)
    assert workflow.can_enter("modeled", done) and workflow.current_stage(done) == "eda"
    assert workflow.invalidate_after("data_loaded", done) == ["planned", "data_loaded"]


def test_project_lifecycle(svc):
    res = plan_project("Customer churn prediction")
    pid = svc.create_project("Churn", res, "guided")
    did, rep = svc.upload(pid, (SAMPLES / "iris.csv").read_bytes(), "iris.csv")
    p = svc.db.get_project(pid)
    assert p["stages_done"] == ["planned", "data_loaded"] and p["plan"]["status"] == "ok"
    assert rep.n_rows == 150
    df = svc.original_frame(pid)
    assert df.shape == (150, 5)
    rep2 = svc.reinspect(pid, delimiter=",", header_row=0)
    assert rep2.n_rows == 150
    svc.db.set_setting("k", "v")
    assert svc.db.get_setting("k") == "v"
    d = svc.db.project_dir(pid)
    assert any(d.rglob("iris.csv"))
    svc.db.delete_project(pid)
    assert svc.db.get_project(pid) is None and not d.exists()
    assert svc.db.query("SELECT * FROM datasets WHERE project_id=?", (pid,)) == []
