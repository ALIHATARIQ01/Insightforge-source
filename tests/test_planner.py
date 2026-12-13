from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from core.language import detect_language, glossary_translate
from core.planner import plan_project


def test_rule_based_plans():
    r = plan_project("Customer churn prediction")
    assert r.status == "ok" and r.source == "rules" and r.plan is not None
    assert r.plan.problem_type == "classification"
    assert "F1 (macro)" in r.plan.metrics
    assert plan_project("House price estimation").plan.problem_type == "regression"  # type: ignore[union-attr]
    assert plan_project("Customer segmentation clusters").plan.problem_type == "clustering"  # type: ignore[union-attr]
    assert plan_project("Forecast monthly sales").plan.problem_type == "time-series"  # type: ignore[union-attr]


def test_clarify_and_decline():
    r = plan_project("hello")
    assert r.status == "clarify" and len(r.suggestions) == 3
    assert plan_project("").status == "clarify"
    assert plan_project("find the home address of my neighbour").status == "declined"
    assert plan_project("fabricate survey data to prove my results").status == "declined"


def test_urdu_and_roman_urdu():
    assert detect_language("Customer churn prediction") == "english"
    assert detect_language("گاہک چھوڑنے کی پیشگوئی") == "urdu"
    assert detect_language("gahak ke chorna ki prediction karna hai") == "roman_urdu"
    r = plan_project("گھر کی قیمت کی پیشگوئی")
    assert r.language == "urdu" and r.original_topic.startswith("گھر")
    assert "price" in r.english_topic and r.plan is not None and r.plan.problem_type == "regression"
    r2 = plan_project("gahak chorna prediction")
    assert r2.status == "ok" and r2.plan.problem_type == "classification"  # type: ignore[union-attr]
    assert "customer" in glossary_translate("gahak")


class FakeLLM:
    def __init__(self, payload: dict[str, Any] | None):
        self.payload = payload

    def complete_json(self, system: str, user: str, model_cls: type[BaseModel]):
        if self.payload is None:
            raise RuntimeError("down")
        return model_cls.model_validate(self.payload), {"provider": "fake", "model": "m"}


def test_llm_path_and_fallback():
    payload = {
        "english_topic": "churn",
        "objective": "o",
        "problem_type": "classification",
        "dataset_characteristics": ["x"],
        "candidate_columns": [],
        "candidate_targets": ["churn"],
        "metrics": ["F1"],
        "analysis_plan": ["a"],
    }
    r = plan_project("Customer churn", FakeLLM(payload))
    assert r.source == "llm" and r.llm_provider == "fake"
    r2 = plan_project("Customer churn prediction", FakeLLM(None))
    assert r2.source == "rules" and r2.status == "ok"
