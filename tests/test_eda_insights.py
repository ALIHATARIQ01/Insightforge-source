from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests

from core.config import ProviderConfig, get_settings
from core.profiler import profile_dataset
from engines.eda import compute_eda, figure, select_charts
from engines.facts import build_facts_pack
from engines.insight import Insight, generate_insights, verify
from engines.llm import DiskCache, LLMClient, LLMError, TokenBucket, extract_json
from engines.numcheck import check_text, collect_numbers
from tests.conftest import SAMPLES


def test_chart_selection_rules():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=100),
            "y": rng.normal(size=100),
            "z": rng.exponential(size=100),
            "c": ["a", "b"] * 50,
            "d": rng.choice(["p", "q", "r"], 100),
            "k": [1] * 100,
            "e": [np.nan] * 100,
        }
    )
    eda = compute_eda(df, profile_dataset(df), target="c")
    kinds = [c.kind for c in eda.charts]
    for k in (
        "type_treemap",
        "missing_bar",
        "missing_matrix",
        "ridgeline",
        "histogram",
        "violin",
        "ecdf",
        "treemap",
        "heatmap",
        "splom",
        "density",
        "violin_by_target",
        "stack_by_target",
        "parallel_categories",
        "radar",
    ):
        assert k in kinds, k
    assert kinds.count("histogram") == 3
    assert any("empty or single-value" in n for n in eda.notes)
    for spec in eda.charts:
        fig = figure(df, spec, eda)
        assert fig.layout.template.layout.colorway[0] == "#4f46e5"
    wide = pd.DataFrame(rng.normal(size=(50, 40)), columns=[f"v{i}" for i in range(40)])
    charts, notes = select_charts(wide, profile_dataset(wide))
    assert sum(c.kind == "histogram" for c in charts) == 12
    hm = next(c for c in charts if c.kind == "heatmap")
    assert len(hm.columns) == 30 and "Limited" in hm.note
    assert any("first 12" in n for n in notes)
    assert select_charts(pd.DataFrame({"a": []}), profile_dataset(pd.DataFrame({"a": []})))[0] == []
    many = pd.DataFrame({"t": [f"class{i % 6}" for i in range(120)], "v": rng.normal(size=120)})
    from engines.eda_figures import _cap_classes

    assert set(_cap_classes(many["t"])) == {"class0", "class1", "class2", "Other"}


def test_chat_answers_from_facts_only():
    from engines.chat import answer_question, retrieve

    df, prof, eda = _messy_eda()
    facts = build_facts_pack(prof, eda, "target")
    a = answer_question("Which columns have missing values?", facts)
    assert a.source == "retrieval" and a.fact_ids
    hits = retrieve("what is related to the target?", facts)
    assert hits and hits[0].category == "target"
    none = answer_question("zzz qqq", facts)
    assert not none.fact_ids and "only answer" in none.answer
    good = {"answer": f"There are {facts.facts[0].values['rows']} rows.", "fact_ids": ["F1"]}
    bad = {"answer": "There are 999999 rows.", "fact_ids": ["F1"]}

    class L:
        def __init__(self, r):
            self.r, self.n = r, 0

        def complete_json(self, s, u, m):
            self.n += 1
            return m.model_validate(self.r[min(self.n - 1, len(self.r) - 1)]), {"provider": "p", "model": "m"}

    assert answer_question("how many rows", facts, L([good])).source == "llm"
    r = answer_question("how many rows", facts, L([bad]))
    assert r.source == "retrieval" and "number check" in r.note


@pytest.mark.parametrize(
    "df",
    [
        pd.DataFrame({"a": [1.0]}),
        pd.DataFrame({"a": [np.nan, np.nan], "b": ["x", "x"]}),
        pd.DataFrame({"a": np.r_[np.ones(99), 1e9]}),
        pd.DataFrame({"a": pd.Series([], dtype=float)}),
    ],
)
def test_eda_edge_cases_no_crash(df):
    eda = compute_eda(df)
    for spec in eda.charts:
        figure(df, spec, eda)
    build_facts_pack(profile_dataset(df), eda)


def _messy_eda():
    df = pd.read_csv(SAMPLES / "breast_cancer.csv")
    prof = profile_dataset(df)
    eda = compute_eda(df, prof, "target")
    return df, prof, eda


def test_eda_and_facts():
    df, prof, eda = _messy_eda()
    assert eda.top_pairs and abs(eda.top_pairs[0]["spearman"]) > 0.9
    assert eda.target_associations[0]["association"] > 0.5
    for spec in eda.charts[:8]:
        figure(df, spec, eda)
    facts = build_facts_pack(prof, eda, "target")
    cats = {f.category for f in facts.facts}
    assert {"size", "distribution", "correlation", "target"} <= cats
    assert any("not evidence of causation" in f.statement for f in facts.facts if f.category == "correlation")
    assert any("causal" in lim for lim in facts.limitations)
    # every template statement passes the number checker
    rep = generate_insights(facts)
    assert rep.source == "template" and not verify(rep.insights, facts)


def test_number_checker():
    facts = {"a": 12.345, "b": [0.4567, -0.62], "s": "rows: 1,025"}
    assert collect_numbers(facts) >= {12.345, 0.4567, -0.62, 1025.0}
    assert check_text("Mean is 12.3 and 12.35, share 45.7%, 1,025 rows", facts).ok
    assert check_text("correlation of 0.62", facts).ok
    r = check_text("Mean is 13.1 and 99% of rows", facts)
    assert not r.ok and r.unverified == ["13.1", "99%"]
    assert not check_text("value -12.3", facts).ok  # sign must match for negatives
    assert check_text("column Q1_2023 has 12.3", facts, names=["Q1_2023"]).ok
    assert check_text("See F12 and M3", facts).ok


class FakeLLM:
    def __init__(self, replies: list[Any]):
        self.replies = replies
        self.calls = 0

    def complete_json(self, system, user, model_cls):
        r = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(r, Exception):
            raise r
        return model_cls.model_validate(r), {"provider": "fake", "model": "fake-1"}


def test_insights_llm_verified_retry_and_fallback():
    df, prof, eda = _messy_eda()
    facts = build_facts_pack(prof, eda, "target")
    f1 = facts.facts[0]
    good = {
        "insights": [
            {
                "title": "Size",
                "text": f"There are {f1.values['rows']} rows.",
                "fact_ids": [f1.id],
                "kind": "finding",
            }
        ]
    }
    bad = {
        "insights": [
            {"title": "Size", "text": "There are 123456 rows.", "fact_ids": [f1.id], "kind": "finding"}
        ]
    }
    r = generate_insights(facts, FakeLLM([good]))
    assert r.source == "llm" and r.attempts == 1 and r.provider == "fake"
    llm = FakeLLM([bad, good])
    r = generate_insights(facts, llm)
    assert (
        r.source == "llm"
        and r.attempts == 2
        and r.rejected[0]["problems"][0]["unverified_numbers"] == ["123456"]
    )
    llm = FakeLLM([bad])
    r = generate_insights(facts, llm)
    assert r.source == "template" and llm.calls == 3 and len(r.rejected) == 3
    r = generate_insights(facts, FakeLLM([LLMError("down")]))
    assert r.source == "template"
    corr = Insight(title="t", text="x and y move together", kind="correlation")
    from engines.insight import _ensure_causal_caveat

    assert "causation" in _ensure_causal_caveat(corr).text


# ---------------------------------------------------------------- LLM adapter (mocked HTTP)
class Resp:
    def __init__(self, status: int, payload: Any = None, text_body: str | None = None):
        self.status_code = status
        self._p = payload
        self._t = text_body

    def json(self):
        if self._t is not None:
            return json.loads(self._t)
        return self._p


def ok(content: str, tokens: int = 10) -> Resp:
    return Resp(200, {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": tokens}})


class FakeSession:
    def __init__(self, script: list[Any]):
        self.script = list(script)
        self.urls: list[str] = []
        self.bodies: list[dict] = []

    def post(self, url, **kw):
        self.urls.append(url)
        self.bodies.append(kw["json"])
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _client(tmp_path, script, providers=2, **over):
    s = get_settings().model_copy(update={"data_dir": tmp_path, "llm_requests_per_minute": 1000, **over})
    provs = [
        ProviderConfig(name=n, base_url=f"https://{n}.example/v1", model=f"m-{n}", api_key="k")
        for n in ["primary", "secondary"][:providers]
    ]
    sess = FakeSession(script)
    return LLMClient(provs, s, session=sess, sleep=lambda _x: None), sess


def test_llm_429_then_fallback_to_secondary(tmp_path):
    c, sess = _client(tmp_path, [Resp(429), Resp(503), Resp(429), ok("hello")])
    text, meta = c.complete_text("sys", "user")
    assert text == "hello" and meta["provider"] == "secondary"
    assert sess.urls[0].startswith("https://primary") and sess.urls[-1].startswith("https://secondary")
    assert sess.bodies[0]["temperature"] == 0.0 and sess.bodies[0]["model"] == "m-primary"


def test_llm_timeout_and_cache_hit(tmp_path):
    c, sess = _client(tmp_path, [requests.Timeout(), ok("cached answer", 42)], providers=1)
    text, meta = c.complete_text("s", "u")
    assert text == "cached answer" and not meta["cached"] and c.tokens == 42
    text2, meta2 = c.complete_text("s", "u")
    assert text2 == "cached answer" and meta2["cached"] and len(sess.urls) == 2


def test_llm_malformed_json_repair(tmp_path):
    from pydantic import BaseModel

    class M(BaseModel):
        x: int

    c, sess = _client(
        tmp_path, [ok("not json"), ok('```json\n{"x": "no"}\n```'), ok('Sure! {"x": 3}')], providers=1
    )
    obj, _ = c.complete_json("s", "u", M)
    assert obj.x == 3 and len(sess.urls) == 3
    c2, _ = _client(tmp_path / "b", [ok("nope"), ok("nope2"), ok("nope3")], providers=1)
    with pytest.raises(LLMError, match="repair"):
        c2.complete_json("s", "u", M)


def test_llm_all_fail_and_budget(tmp_path):
    c, _ = _client(tmp_path, [Resp(500)] * 6)
    with pytest.raises(LLMError, match="All LLM providers failed"):
        c.complete_text("s", "u")
    c2, _ = _client(tmp_path / "b", [ok("a"), ok("b")], providers=1, llm_max_calls_per_run=1)
    c2.complete_text("s", "1")
    with pytest.raises(LLMError, match="budget"):
        c2.complete_text("s", "2")
    c3, _ = _client(tmp_path / "c", [Resp(401)], providers=1)
    with pytest.raises(LLMError, match="401"):
        c3.complete_text("s", "u")


def test_token_bucket_and_cache_key(tmp_path):
    t = [0.0]
    slept: list[float] = []

    def clock():
        return t[0]

    def sleep(x):
        slept.append(x)
        t[0] += x

    b = TokenBucket(60, clock=clock, sleep=sleep)
    for _ in range(60):
        assert b.acquire() == 0.0
    assert b.acquire() > 0 and slept
    assert DiskCache.key("p", "m", "x", 0.0) != DiskCache.key("p", "m2", "x", 0.0)
    assert extract_json('text {"a": [1]} tail') == {"a": [1]}


def test_anthropic_backend_mocked(tmp_path):
    class Block:
        type = "text"
        text = '{"x": 1}'

    class Usage:
        input_tokens = 5
        output_tokens = 7

    class R:
        content = [Block()]
        stop_reason = "end_turn"
        usage = Usage()

    seen: dict[str, Any] = {}

    class Msgs:
        def create(self, **kw):
            seen.update(kw)
            return R()

    class Beta:
        messages = Msgs()

    class Client:
        beta = Beta()

    s = get_settings().model_copy(update={"data_dir": tmp_path})
    p = ProviderConfig(name="anthropic", kind="anthropic", base_url="", model="some-model", api_key="k")
    c = LLMClient([p], s, anthropic_factory=lambda _p: Client(), sleep=lambda _x: None)
    text, meta = c.complete_text("sys", "u")
    assert (
        text == '{"x": 1}' and c.tokens == 12 and "temperature" not in seen and seen["model"] == "some-model"
    )


def test_ollama_config_order_and_json_mode(monkeypatch, tmp_path):
    from core import config

    for k in (
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_API_KEY",
        "LLM2_BASE_URL",
        "LLM2_MODEL",
        "LLM2_API_KEY",
        "OLLAMA_BASE_URL",
    ):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    provs = config._providers_from_env()
    assert (
        len(provs) == 1
        and provs[0].base_url == "http://localhost:11434/v1"
        and provs[0].json_mode
        and provs[0].timeout == 300
    )
    assert provs[0].label == "ollama (llama3.2:3b)"
    monkeypatch.setenv("LLM_BASE_URL", "https://x.example/v1")
    monkeypatch.setenv("LLM_MODEL", "m")
    monkeypatch.setenv("LLM_API_KEY", "k")
    assert [p.name for p in config._providers_from_env()] == ["primary", "ollama"]
    monkeypatch.setenv("LLM_PROVIDERS", "ollama")
    assert [p.name for p in config._providers_from_env()] == ["ollama"]
    s = get_settings().model_copy(update={"data_dir": tmp_path, "llm_requests_per_minute": 1000})
    sess = FakeSession([ok('<think>hmm</think>{"x": 1}')])
    c = LLMClient(config._providers_from_env(), s, session=sess, sleep=lambda _x: None)
    from pydantic import BaseModel

    class M(BaseModel):
        x: int

    obj, meta = c.complete_json("s", "u", M)
    assert getattr(obj, "x") == 1 and sess.bodies[0]["response_format"] == {"type": "json_object"}
    assert sess.urls[0] == "http://localhost:11434/v1/chat/completions"


def test_connection_error_moves_on_and_reasons(tmp_path):
    c, sess = _client(tmp_path, [requests.ConnectionError(), ok("fine")])
    text, meta = c.complete_text("s", "u")
    assert meta["provider"] == "secondary" and len(sess.urls) == 2  # no retries against a dead server
    c2, _ = _client(tmp_path / "b", [requests.ConnectionError()], providers=1)
    df, prof, eda = _messy_eda()
    facts = build_facts_pack(prof, eda, "target")
    r = generate_insights(facts, c2)
    assert r.fallback_reason == "llm_unavailable" and "cannot connect" in r.fallback_detail
    bad = {
        "insights": [
            {"title": "Size", "text": "There are 123456 rows.", "fact_ids": ["F1"], "kind": "finding"}
        ]
    }
    r = generate_insights(facts, FakeLLM([bad]))
    assert r.fallback_reason == "failed_number_check" and "123456" in r.fallback_detail
    assert generate_insights(facts).fallback_reason == "no_llm"
    c3, _ = _client(tmp_path / "c", [Resp(404, {"error": {"message": "model not found"}})], providers=1)
    r = generate_insights(facts, c3)
    assert (
        r.fallback_reason == "llm_unavailable"
        and "404" in r.fallback_detail
        and "model not found" in r.fallback_detail
    )


def test_chat_relation_question_prefers_target_associations():
    from engines.chat import retrieve
    from engines.facts import Fact, FactsPack

    pack = FactsPack(
        dataset={},
        limitations=[],
        facts=[
            Fact(
                id="F1",
                category="quality",
                statement="Column 'x' has 3.0% missing values.",
                values={"column": "x", "pct_missing": 3.0},
            ),
            Fact(
                id="F2",
                category="target",
                statement="'x' is associated with 'churn' (eta 0.14).",
                values={"feature": "x", "association": 0.14, "measure": "eta"},
            ),
        ],
    )
    assert retrieve("Which column is most related to churn?", pack, k=1)[0].id == "F2"
