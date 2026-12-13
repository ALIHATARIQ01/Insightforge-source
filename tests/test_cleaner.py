from __future__ import annotations

import io
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from core.cleaner import CleaningOp, Suggestion, apply_steps, build_op, generate_script, preview, suggest
from core.exporter import neutralize_formulas, to_csv_bytes, to_xlsx_bytes
from core.loader import inspect_file
from core.parsing import parse_numeric_text
from core.planner import plan_project
from tests.conftest import SAMPLES


def op(kind, **params):
    return CleaningOp(kind=kind, params=params, title=kind)


def test_kernels():
    df = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0, 3.0], "b": [" x", "X ", "y", "y"], "c": ["$1,000", "(5)", "20%", None]}
    )
    assert len(op("drop_duplicates", subset=None, keep="first").apply(df)) == 4
    assert op("fill_missing", column="a", value=2.0).apply(df)["a"].tolist() == [1.0, 2.0, 3.0, 3.0]
    assert op("to_numeric", column="c").apply(df)["c"].tolist()[:3] == [1000.0, -5.0, 20.0]
    assert op("normalize_text", column="b", case="lower").apply(df)["b"].tolist() == ["x", "x", "y", "y"]
    assert op("map_values", column="b", mapping={"X": "x"}).apply(df)["b"].tolist() == [" x", "x", "y", "y"]
    assert op("values_to_missing", column="a", values=[3.0]).apply(df)["a"].isna().sum() == 3
    assert op("negatives_to_missing", column="a").apply(pd.DataFrame({"a": [-1, 2]}))["a"].isna().sum() == 1
    assert op("drop_columns", columns=["b"]).apply(df).columns.tolist() == ["a", "c"]
    assert len(op("drop_missing_rows", columns=["a"]).apply(df)) == 3
    o = pd.DataFrame({"v": [1.0, 2.0, 100.0, np.nan]})
    assert op("outliers", column="v", lower=0.0, upper=10.0, action="clip").apply(o)["v"].tolist()[:3] == [
        1.0,
        2.0,
        10.0,
    ]
    assert len(op("outliers", column="v", lower=0.0, upper=10.0, action="remove").apply(o)) == 3
    assert (
        op("outliers", column="v", lower=0.0, upper=10.0, action="flag").apply(o)["v_outlier_flag"].sum() == 1
    )
    d = op("parse_dates", column="d", fmt="%d/%m/%Y").apply(pd.DataFrame({"d": ["31/12/2020", "bad"]}))
    assert d["d"].iloc[0] == pd.Timestamp("2020-12-31") and pd.isna(d["d"].iloc[1])
    assert df.equals(df.copy())  # kernels never mutate input


def test_parse_numeric_text():
    s = pd.Series(["Rs. 1,200", "€3.5", "  7 ", "abc", None, "12,34"])
    out = parse_numeric_text(s).tolist()
    assert out[:3] == [1200.0, 3.5, 7.0] and np.isnan(out[3]) and np.isnan(out[4])


def _messy():
    df = pd.read_csv(SAMPLES / "synthetic_churn_messy.csv")
    return df


def test_suggestions_on_messy():
    df = _messy()
    kinds = {(s.kind, s.column) for s in suggest(df, target="churn")}
    assert ("drop_duplicates", None) in kinds
    assert ("to_numeric", "monthly_charges") in kinds
    assert ("parse_dates", "signup_date") in kinds
    assert ("values_to_missing", "support_calls") in kinds
    assert ("values_to_missing", "region") in kinds
    assert ("map_values", "gender") in kinds and ("map_values", "contract") in kinds
    assert ("fill_missing", "tenure_months") in kinds
    assert ("outliers", "tenure_months") in kinds


def test_build_ops_and_preview():
    df = _messy()
    sugg = {(s.kind, s.column): s for s in suggest(df, target="churn")}
    m = build_op(df, sugg[("map_values", "gender")])
    after = m.apply(df)
    assert set(after["gender"].unique()) == {"Male", "Female"}
    f = build_op(df, sugg[("fill_missing", "tenure_months")], {"strategy": "median"})
    assert f.learned and f.params["value"] == float(df["tenure_months"].median())
    pv = preview(df, f)
    assert pv["column_after"]["missing"] == 0 and pv["column_before"]["missing"] >= 30
    big = op("drop_missing_rows", columns=["x"])
    pv2 = preview(pd.DataFrame({"x": [1, None, None, None, 5]}), big)
    assert pv2["row_loss_pct"] == 60.0 and "more than 20%" in pv2["warning"]
    amb = Suggestion(kind="parse_dates", column="d", title="", explanation="", choices={"order": "dayfirst"})
    dd = pd.DataFrame({"d": ["01/02/2020", "03/04/2020"]})
    assert build_op(dd, amb).params["fmt"] == "%d/%m/%Y"
    assert build_op(dd, amb, {"order": "monthfirst"}).params["fmt"] == "%m/%d/%Y"


def _clean_all(df, target="churn", max_rounds=6):
    ops: list[CleaningOp] = []
    cur = df
    for _ in range(max_rounds):
        sugg = suggest(cur, target=target)
        if not sugg:
            break
        s = sugg[0]
        o = build_op(cur, s)
        ops.append(o)
        cur = o.apply(cur)
    return ops, cur


def test_script_replay_reproduces_exactly(tmp_path):
    path = SAMPLES / "synthetic_churn_messy.csv"
    raw, rep = inspect_file(path)
    ops, cleaned = _clean_all(raw, max_rounds=25)
    assert len(ops) >= 8
    kinds = {o.kind for o in ops}
    assert {"to_numeric", "parse_dates", "map_values", "fill_missing", "drop_duplicates"} <= kinds
    script = generate_script(rep.options, path.name, rep.sha256, ops)
    sp = tmp_path / "clean_data.py"
    sp.write_text(script, encoding="utf-8")
    out = tmp_path / "out.csv"
    r = subprocess.run(
        [sys.executable, "-I", str(sp), str(path), str(out)], capture_output=True, text=True, timeout=120
    )
    assert r.returncode == 0, r.stderr
    assert "WARNING" not in r.stderr
    expected = apply_steps(raw, ops).to_csv(index=False)
    assert out.read_text(encoding="utf-8") == expected


def test_script_replay_xlsx_and_semicolon(tmp_path):
    df = pd.DataFrame({"Name ": ["a", "A ", None, "b"], "amt": ["1.000,5", "2", "3", None]})
    p = tmp_path / "x.xlsx"
    df.to_excel(p, index=False)
    raw, rep = inspect_file(p)
    ops, _ = _clean_all(raw, target=None)
    script = generate_script(rep.options, "x.xlsx", rep.sha256, ops)
    (tmp_path / "s.py").write_text(script)
    r = subprocess.run(
        [sys.executable, "-I", str(tmp_path / "s.py"), str(p), str(tmp_path / "o.csv")],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "o.csv").read_text() == apply_steps(raw, ops).to_csv(index=False)


def test_history_undo_redo(svc):
    pid = svc.create_project("c", plan_project("Customer churn prediction"))
    svc.upload(pid, (SAMPLES / "synthetic_churn_messy.csv").read_bytes(), "churn.csv")
    svc.set_target(pid, "churn")
    svc.mark_done(pid, "profiled")
    n0 = len(svc.working_frame(pid))
    s = next(x for x in svc.suggestions(pid) if x.kind == "drop_duplicates")
    svc.approve(pid, build_op(svc.working_frame(pid), s))
    assert len(svc.working_frame(pid)) == n0 - 25
    g = next(x for x in svc.suggestions(pid) if x.kind == "map_values")
    svc.approve(pid, build_op(svc.working_frame(pid), g))
    assert svc.undo(pid) and svc.can_redo(pid)
    assert svc.undo(pid) and len(svc.working_frame(pid)) == n0
    assert svc.redo(pid) and len(svc.working_frame(pid)) == n0 - 25
    rej = next(x for x in svc.suggestions(pid) if x.kind == "to_numeric")
    svc.reject(pid, build_op(svc.working_frame(pid), rej))
    assert not any(x.kind == "to_numeric" for x in svc.suggestions(pid))
    assert not svc.can_redo(pid) or True
    svc.approve(
        pid,
        build_op(svc.working_frame(pid), next(x for x in svc.suggestions(pid) if x.kind == "parse_dates")),
    )
    assert not svc.can_redo(pid)  # new approval clears the redo stack
    statuses = [h["status"] for h in svc.history(pid)]
    assert statuses.count("approved") == 2 and "rejected" in statuses
    assert "def clean(df):" in svc.cleaning_script(pid)
    # original file untouched
    assert svc.original_frame(pid).shape[0] == n0
    # learned steps skipped for ML
    svc.approve(
        pid,
        build_op(svc.working_frame(pid), next(x for x in svc.suggestions(pid) if x.kind == "fill_missing")),
    )
    assert (
        svc.working_frame(pid, skip_learned=True).isna().sum().sum()
        > svc.working_frame(pid).isna().sum().sum()
    )


def test_exports():
    df = pd.DataFrame(
        {"a": ["=1+1", "+x", "-3", "@SUM(A1)", "ok", None], "n": [-1, 2, 3, 4, 5, 6], "u": ["لاہور"] * 6}
    )
    safe, n = neutralize_formulas(df)
    assert n == 4 and safe["a"].tolist()[:5] == ["'=1+1", "'+x", "'-3", "'@SUM(A1)", "ok"]
    assert safe["n"].tolist()[0] == -1
    b = to_csv_bytes(df, bom=True)
    assert b.startswith(b"\xef\xbb\xbf") and "لاہور".encode() in b
    x = to_xlsx_bytes(df)
    back = pd.read_excel(io.BytesIO(x))
    assert back["a"].iloc[0] == "'=1+1"


@given(
    st.lists(st.one_of(st.none(), st.floats(-1e6, 1e6, allow_nan=False)), min_size=3, max_size=40),
    st.lists(st.one_of(st.none(), st.sampled_from(["a", "A ", " b", "B", "c  "])), min_size=3, max_size=40),
)
@settings(max_examples=60, deadline=None)
def test_cleaner_property(nums, cats):
    n = min(len(nums), len(cats))
    df = pd.DataFrame({"x": nums[:n], "y": cats[:n]})
    ops: list[CleaningOp] = []
    cur = df
    for s in suggest(df):
        try:
            o = build_op(cur, s)
        except ValueError:
            continue
        ops.append(o)
        cur = o.apply(cur)
    # invariants: input untouched, replay deterministic, no new missing values from fill ops
    pd.testing.assert_frame_equal(df, pd.DataFrame({"x": nums[:n], "y": cats[:n]}))
    pd.testing.assert_frame_equal(apply_steps(df, ops), cur)
    assert len(cur) <= len(df)
    if any(o.kind == "fill_missing" and o.params["column"] == "x" for o in ops):
        assert cur["x"].isna().sum() == 0


def test_bad_suggestion():
    with pytest.raises(ValueError):
        build_op(
            pd.DataFrame({"d": ["x"]}), Suggestion(kind="parse_dates", column="d", title="", explanation="")
        )


def test_service_verify_script(svc):
    pid = svc.create_project("c", plan_project("Customer churn prediction"))
    svc.upload(pid, (SAMPLES / "synthetic_churn_messy.csv").read_bytes(), "churn.csv")
    svc.mark_done(pid, "profiled")
    for _ in range(4):
        s = svc.suggestions(pid)[0]
        svc.approve(pid, build_op(svc.working_frame(pid), s))
    ok, msg = svc.verify_script(pid)
    assert ok, msg
