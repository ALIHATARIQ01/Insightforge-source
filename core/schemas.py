"""Pydantic v2 schemas shared across the application."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ProblemType = Literal["classification", "regression", "clustering", "time-series"]


class ProjectPlan(BaseModel):
    """Strict planner output."""

    objective: str
    problem_type: ProblemType
    dataset_characteristics: list[str] = Field(min_length=1)
    candidate_columns: list[str] = Field(default_factory=list)
    candidate_targets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(min_length=1)
    analysis_plan: list[str] = Field(min_length=1)


class PlannerResult(BaseModel):
    status: Literal["ok", "clarify", "declined"]
    original_topic: str
    language: Literal["english", "urdu", "roman_urdu"] = "english"
    english_topic: str = ""
    plan: ProjectPlan | None = None
    message: str = ""
    suggestions: list[str] = Field(default_factory=list)
    source: Literal["llm", "rules"] = "rules"
    llm_provider: str = ""
    llm_model: str = ""


class LoadOptions(BaseModel):
    """Everything needed to re-read the original file deterministically (also used by the script)."""

    file_type: Literal["csv", "xlsx"]
    encoding: str = "utf-8"
    delimiter: str = ","
    sheet_name: str | None = None
    header_row: int = 0  # 0-based physical row of the header
    column_names: list[str] = Field(default_factory=list)  # sanitized final names


class LoadReport(BaseModel):
    options: LoadOptions
    n_rows: int
    n_cols: int
    sha256: str
    size_bytes: int
    sheets: list[str] = Field(default_factory=list)
    suggested_header_row: int = 0
    merged_cells: int = 0
    renamed_columns: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    sampled_for_analysis: bool = False


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    semantic: Literal["numeric", "categorical", "datetime", "text", "id", "boolean", "empty"]
    n_missing: int
    pct_missing: float
    n_unique: int
    is_constant: bool = False
    is_near_constant: bool = False
    is_high_cardinality: bool = False
    is_mixed_type: bool = False
    numeric_as_text: bool = False
    date_ambiguity: Literal["none", "dayfirst", "monthfirst", "ambiguous"] = "none"
    sentinels: dict[str, int] = Field(default_factory=dict)
    impossible_negatives: int = 0
    impossible_dates: int = 0
    stats: dict[str, Any] = Field(default_factory=dict)
    top_values: list[tuple[str, int]] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    n_rows: int
    n_cols: int
    n_duplicate_rows: int
    pct_rows_with_missing: float
    total_missing_cells: int
    columns: list[ColumnProfile]
    potential_targets: list[str] = Field(default_factory=list)
    potential_leakage: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def column(self, name: str) -> ColumnProfile:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(name)
