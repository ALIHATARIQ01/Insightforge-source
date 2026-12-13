"""Facts pack: the only material the LLM may explain. Built exclusively from computed results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from core.schemas import DatasetProfile
from engines.eda import EDAResult


class Fact(BaseModel):
    id: str
    category: str  # size | quality | distribution | correlation | category | target | model | cleaning
    statement: str  # template sentence (used directly by the no-LLM fallback)
    values: dict[str, Any] = Field(default_factory=dict)


class FactsPack(BaseModel):
    dataset: dict[str, Any]
    facts: list[Fact]
    limitations: list[str]

    def by_id(self) -> dict[str, Fact]:
        return {f.id: f for f in self.facts}


def r2(x: float) -> float:
    return round(float(x), 2)


def r1(x: float) -> float:
    return round(float(x), 1)


def build_facts_pack(
    prof: DatasetProfile,
    eda: EDAResult,
    target: str | None = None,
    model_summary: dict[str, Any] | None = None,
    n_cleaning_steps: int = 0,
    sampled: bool = False,
) -> FactsPack:
    facts: list[Fact] = []

    def add(cat: str, statement: str, **values: Any) -> None:
        facts.append(Fact(id=f"F{len(facts) + 1}", category=cat, statement=statement, values=values))

    add(
        "size",
        f"The analysed dataset has {eda.n_rows} rows and {eda.n_cols} columns.",
        rows=eda.n_rows,
        columns=eda.n_cols,
    )
    if n_cleaning_steps:
        add(
            "cleaning",
            f"{n_cleaning_steps} cleaning steps were approved before this analysis.",
            steps=n_cleaning_steps,
        )
    if prof.n_duplicate_rows:
        add(
            "quality",
            f"{prof.n_duplicate_rows} rows are exact duplicates.",
            duplicate_rows=prof.n_duplicate_rows,
        )
    if eda.missing:
        worst = sorted(eda.missing.items(), key=lambda kv: -kv[1])[:5]
        for col, pct in worst:
            add("quality", f"Column '{col}' has {r1(pct)}% missing values.", column=col, pct_missing=r1(pct))
        add(
            "quality",
            f"{r1(prof.pct_rows_with_missing)}% of rows have at least one missing value.",
            pct_rows_with_missing=r1(prof.pct_rows_with_missing),
        )
    else:
        add("quality", "No missing values remain in the analysed dataset.", total_missing=0)
    skewed = sorted(eda.numeric_summary.items(), key=lambda kv: -abs(kv[1]["skew"]))[:5]
    for col, st in skewed:
        shape = (
            "strongly right-skewed"
            if st["skew"] > 1
            else "strongly left-skewed"
            if st["skew"] < -1
            else "roughly symmetric"
        )
        add(
            "distribution",
            f"'{col}' has mean {r2(st['mean'])}, median {r2(st['median'])} and skewness {r2(st['skew'])} ({shape}).",
            column=col,
            mean=r2(st["mean"]),
            median=r2(st["median"]),
            skew=r2(st["skew"]),
            min=r2(st["min"]),
            max=r2(st["max"]),
        )
    for col, n_out in sorted(eda.outliers.items(), key=lambda kv: -kv[1])[:5]:
        if n_out:
            add(
                "quality",
                f"'{col}' has {n_out} values outside the 1.5×IQR range (potential outliers).",
                column=col,
                outliers=n_out,
            )
    for p in eda.top_pairs[:3]:
        if abs(p["spearman"]) >= 0.3:
            direction = "positive" if p["spearman"] > 0 else "negative"
            add(
                "correlation",
                f"'{p['a']}' and '{p['b']}' show a {direction} association (Spearman {r2(p['spearman'])}, Pearson {r2(p['pearson'])}). "
                "This is a correlation, not evidence of causation.",
                a=p["a"],
                b=p["b"],
                spearman=r2(p["spearman"]),
                pearson=r2(p["pearson"]),
            )
    for col, cs in eda.categorical_summary.items():
        if cs["top_share_pct"] >= 50 and col != target:
            add(
                "category",
                f"In '{col}', the value '{cs['top']}' accounts for {r1(cs['top_share_pct'])}% of rows.",
                column=col,
                top=cs["top"],
                top_share_pct=r1(cs["top_share_pct"]),
            )
    limitations: list[str] = []
    if target and target in prof.potential_targets + [c.name for c in prof.columns]:
        tc = prof.column(target)
        if tc.top_values and tc.n_unique <= 20:
            total = sum(v for _, v in tc.top_values)
            shares = {k: r1(100 * v / total) for k, v in tc.top_values}
            add(
                "target",
                f"Target '{target}' class shares: "
                + ", ".join(f"{k}: {v}%" for k, v in shares.items())
                + ".",
                target=target,
                shares=shares,
            )
            if min(shares.values()) < 10:
                limitations.append(
                    f"The target '{target}' is imbalanced (smallest class {min(shares.values())}%); accuracy alone is misleading."
                )
        elif tc.stats:
            add(
                "target",
                f"Target '{target}' has mean {r2(tc.stats['mean'])} and median {r2(tc.stats['median'])}.",
                target=target,
                mean=r2(tc.stats["mean"]),
                median=r2(tc.stats["median"]),
            )
        for a in eda.target_associations[:3]:
            if a["association"] >= 0.1:
                add(
                    "target",
                    f"'{a['feature']}' is associated with '{target}' ({a['measure']} {r2(a['association'])}). Association does not imply that '{a['feature']}' causes '{target}'.",
                    feature=a["feature"],
                    association=r2(a["association"]),
                    measure=a["measure"],
                )
    if model_summary:
        for i, f in enumerate(model_summary.get("facts", [])):
            facts.append(
                Fact(id=f"M{i + 1}", category="model", statement=f["statement"], values=f.get("values", {}))
            )
        limitations += model_summary.get("limitations", [])
    if eda.n_rows < 100:
        limitations.append(f"Only {eda.n_rows} rows were analysed; estimates are uncertain.")
    high_missing = [c for c, p in eda.missing.items() if p > 20]
    if high_missing:
        limitations.append(
            f"High missingness (>20%) in: {', '.join(high_missing[:5])}; conclusions about these columns are less reliable."
        )
    if sampled:
        limitations.append(
            "EDA used a random sample of rows because the dataset exceeds the analysis row cap."
        )
    if not target:
        limitations.append("No target column was confirmed, so findings are descriptive only.")
    limitations.append(
        "All relationships reported are statistical associations in this dataset, not causal effects."
    )
    return FactsPack(
        dataset={"rows": eda.n_rows, "columns": eda.n_cols, "target": target},
        facts=facts,
        limitations=limitations,
    )
