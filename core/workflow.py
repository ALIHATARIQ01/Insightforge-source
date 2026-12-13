"""Explicit workflow state machine. Persisted per project (stage + stages_done) in SQLite."""

from __future__ import annotations

from typing import Literal

Stage = Literal["planned", "data_loaded", "profiled", "cleaned", "eda", "insights", "modeled", "reported"]

STAGES: list[Stage] = [
    "planned",
    "data_loaded",
    "profiled",
    "cleaned",
    "eda",
    "insights",
    "modeled",
    "reported",
]
LABELS: dict[Stage, str] = {
    "planned": "Plan",
    "data_loaded": "Data",
    "profiled": "Profile",
    "cleaned": "Clean",
    "eda": "EDA",
    "insights": "Insights",
    "modeled": "Models",
    "reported": "Report",
}
# Explicit prerequisites: modelling does not need EDA; the report needs cleaned data and covers
# whatever optional stages (EDA, insights, models) were run.
PREREQS: dict[Stage, list[Stage]] = {
    "planned": [],
    "data_loaded": ["planned"],
    "profiled": ["data_loaded"],
    "cleaned": ["profiled"],
    "eda": ["cleaned"],
    "insights": ["eda"],
    "modeled": ["cleaned"],
    "reported": ["cleaned"],
}


class TransitionError(ValueError):
    pass


def prerequisites(stage: Stage) -> list[Stage]:
    return PREREQS[stage]


def can_enter(stage: Stage, done: list[str]) -> bool:
    return all(p in done for p in prerequisites(stage))


def complete(stage: Stage, done: list[str]) -> list[str]:
    """Mark a stage done; raise if prerequisites are missing."""
    if not can_enter(stage, done):
        missing = [p for p in prerequisites(stage) if p not in done]
        raise TransitionError(f"Cannot complete '{stage}' before: {', '.join(missing)}")
    out: list[str] = [s for s in STAGES if s in done or s == stage]
    return out


def invalidate_after(stage: Stage, done: list[str]) -> list[str]:
    """When an upstream stage changes (new data, new cleaning), downstream results become stale."""
    idx = STAGES.index(stage)
    return [s for s in done if STAGES.index(s) <= idx]  # type: ignore[arg-type]


def current_stage(done: list[str]) -> Stage:
    """The next stage to work on (first stage not done)."""
    for s in STAGES:
        if s not in done:
            return s
    return "reported"
