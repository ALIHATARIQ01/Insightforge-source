"""Cleaning assistant: issue detection, operation building, previews, replay and script generation."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core import cleaning_kernels as K
from core.parsing import NUMERIC_SENTINELS, best_date_format, parse_numeric_text
from core.profiler import profile_dataset
from core.schemas import DatasetProfile, LoadOptions
from core.stats import iqr_bounds, is_numeric, zscore_bounds

KERNELS: dict[str, Callable[..., pd.DataFrame]] = {
    "drop_duplicates": K.k_drop_duplicates,
    "fill_missing": K.k_fill_missing,
    "to_numeric": K.k_to_numeric,
    "parse_dates": K.k_parse_dates,
    "normalize_text": K.k_normalize_text,
    "values_to_missing": K.k_values_to_missing,
    "negatives_to_missing": K.k_negatives_to_missing,
    "outliers": K.k_outliers,
    "map_values": K.k_map_values,
    "drop_columns": K.k_drop_columns,
    "drop_missing_rows": K.k_drop_missing_rows,
}
ROW_LOSS_WARN = 0.20


class CleaningOp(BaseModel):
    """A frozen, replayable operation: kernel name + literal params (+ human-readable text)."""

    kind: str
    params: dict[str, Any]
    title: str
    explanation: str = ""
    learned: bool = False  # statistics learned from data -> re-fit inside the ML pipeline instead

    def signature(self) -> str:
        return hashlib.sha256(
            json.dumps([self.kind, self.params], sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return KERNELS[self.kind](df, **self.params)

    def code(self) -> str:
        return f"df = {KERNELS[self.kind].__name__}(df, **{self.params!r})"


class Suggestion(BaseModel):
    kind: str
    column: str | None
    title: str
    explanation: str
    choices: dict[str, Any] = Field(default_factory=dict)
    options: dict[str, list[Any]] = Field(default_factory=dict)


def _py(v: Any) -> Any:
    """Convert numpy scalars to plain Python literals (so repr() in scripts is valid Python)."""
    if isinstance(v, np.generic):
        return v.item()
    return v


def apply_steps(df: pd.DataFrame, ops: list[CleaningOp], skip_learned: bool = False) -> pd.DataFrame:
    out = df
    for op in ops:
        if skip_learned and op.learned:
            continue
        out = op.apply(out)
    return out


# ---------------------------------------------------------------- suggestions
def suggest(
    df: pd.DataFrame, profile: DatasetProfile | None = None, target: str | None = None
) -> list[Suggestion]:
    prof = profile or profile_dataset(df)
    out: list[Suggestion] = []
    if prof.n_duplicate_rows:
        out.append(
            Suggestion(
                kind="drop_duplicates",
                column=None,
                title=f"Remove {prof.n_duplicate_rows} exact duplicate rows",
                explanation="Identical rows usually come from repeated exports or joins and bias statistics and models.",
            )
        )
    for c in prof.columns:
        name = c.name
        if c.semantic == "empty":
            out.append(
                Suggestion(
                    kind="drop_columns",
                    column=name,
                    title=f"Drop empty column '{name}'",
                    explanation="The column has no values at all.",
                )
            )
            continue
        if c.is_constant and name != target:
            out.append(
                Suggestion(
                    kind="drop_columns",
                    column=name,
                    title=f"Drop constant column '{name}'",
                    explanation="Every non-missing value is the same, so it carries no information.",
                )
            )
            continue
        if c.sentinels:
            vals = list(c.sentinels)
            out.append(
                Suggestion(
                    kind="values_to_missing",
                    column=name,
                    title=f"Treat placeholder values in '{name}' as missing: {', '.join(vals)}",
                    explanation="Values such as -999, '?', 'unknown' are common placeholders for 'no data'; leaving them in distorts averages and categories.",
                    choices={"values": vals},
                )
            )
        if c.impossible_negatives:
            out.append(
                Suggestion(
                    kind="negatives_to_missing",
                    column=name,
                    title=f"Treat {c.impossible_negatives} negative values in '{name}' as missing",
                    explanation=f"The column name suggests a quantity that cannot be negative ('{name}').",
                )
            )
        if c.numeric_as_text:
            out.append(
                Suggestion(
                    kind="to_numeric",
                    column=name,
                    title=f"Convert '{name}' from text to numbers",
                    explanation="Values look numeric but are stored as text (currency symbols, thousands separators or % signs). Percentages keep their units (e.g. 45% becomes 45).",
                )
            )
        if c.semantic == "datetime" and not pd.api.types.is_datetime64_any_dtype(df[name]):
            if c.date_ambiguity == "ambiguous":
                out.append(
                    Suggestion(
                        kind="parse_dates",
                        column=name,
                        title=f"Parse '{name}' as dates (choose day/month order)",
                        explanation="Every value fits both dd/mm and mm/dd, so the order cannot be detected. Please choose it.",
                        choices={"order": "dayfirst"},
                        options={"order": ["dayfirst", "monthfirst"]},
                    )
                )
            else:
                out.append(
                    Suggestion(
                        kind="parse_dates",
                        column=name,
                        title=f"Parse '{name}' as dates ({c.stats.get('date_format', 'auto')})",
                        explanation="Dates stored as text cannot be sorted, filtered by period or used for time-based splits.",
                        choices={"order": c.date_ambiguity if c.date_ambiguity != "none" else "auto"},
                    )
                )
        if c.semantic in ("categorical", "boolean") and not is_numeric(df[name]):
            raw = df[name].dropna().astype(str)
            stripped = raw.str.strip().str.replace(r"\s+", " ", regex=True)
            if stripped.str.lower().nunique() < stripped.nunique():
                out.append(
                    Suggestion(
                        kind="map_values",
                        column=name,
                        title=f"Merge category spelling variants in '{name}'",
                        explanation="Some categories differ only by case or spaces (e.g. 'Male' / 'male '). They are mapped to the most frequent spelling.",
                    )
                )
            elif (raw != stripped).any():
                out.append(
                    Suggestion(
                        kind="normalize_text",
                        column=name,
                        title=f"Trim extra spaces in '{name}'",
                        explanation="Leading/trailing or repeated spaces create false distinct categories.",
                        choices={"case": "none"},
                        options={"case": ["none", "lower", "title"]},
                    )
                )
        if c.n_missing and c.semantic != "empty":
            if c.pct_missing > 60 and name != target:
                out.append(
                    Suggestion(
                        kind="drop_columns",
                        column=name,
                        title=f"Drop '{name}' ({c.pct_missing}% missing)",
                        explanation="Most values are missing; imputing them would mostly invent data.",
                    )
                )
            elif name == target:
                out.append(
                    Suggestion(
                        kind="drop_missing_rows",
                        column=name,
                        title=f"Drop {c.n_missing} rows with missing target '{name}'",
                        explanation="Rows without a target value cannot be used for supervised learning.",
                    )
                )
            else:
                numeric = is_numeric(df[name])
                strat = ("median" if abs(c.stats.get("skew", 0.0)) > 1 else "mean") if numeric else "mode"
                out.append(
                    Suggestion(
                        kind="fill_missing",
                        column=name,
                        title=f"Fill {c.n_missing} missing values in '{name}'",
                        explanation=(
                            "Missing values are filled with a single statistic computed on the whole dataset for EDA and export. "
                            "For modelling, InsightForge re-fits imputation inside the ML pipeline on training folds only."
                        ),
                        choices={"strategy": strat, "constant": ""},
                        options={
                            "strategy": (
                                ["mean", "median", "mode", "constant"] if numeric else ["mode", "constant"]
                            )
                        },
                    )
                )
        if c.semantic == "numeric" and c.n_unique > 10 and name != target:
            s = df[name].dropna().astype(float)
            lo, hi = iqr_bounds(s)
            n_out = int(((s < lo) | (s > hi)).sum())
            if n_out:
                out.append(
                    Suggestion(
                        kind="outliers",
                        column=name,
                        title=f"Handle {n_out} outliers in '{name}' (IQR rule)",
                        explanation="Values far outside the typical range may be errors or genuine extremes. Clip them, remove the rows, add a flag column, or reject to keep them.",
                        choices={"method": "iqr", "action": "clip"},
                        options={"method": ["iqr", "zscore"], "action": ["clip", "remove", "flag"]},
                    )
                )
    return out


def build_op(df: pd.DataFrame, s: Suggestion, choices: dict[str, Any] | None = None) -> CleaningOp:
    """Freeze a suggestion into a replayable operation, computing any statistics from `df` now."""
    ch = {**s.choices, **(choices or {})}
    col = s.column
    title, expl = s.title, s.explanation
    if s.kind == "drop_duplicates":
        return CleaningOp(
            kind=s.kind, params={"subset": None, "keep": "first"}, title=title, explanation=expl
        )
    assert col is not None
    if s.kind == "drop_columns":
        return CleaningOp(kind=s.kind, params={"columns": [col]}, title=title, explanation=expl)
    if s.kind == "drop_missing_rows":
        return CleaningOp(kind=s.kind, params={"columns": [col]}, title=title, explanation=expl)
    if s.kind == "values_to_missing":
        vals: list[Any] = []
        for v in ch["values"]:
            try:
                f = float(v)
                vals.append(int(f) if f.is_integer() and float(f) in NUMERIC_SENTINELS else f)
            except ValueError:
                vals.append(v)
        if not is_numeric(df[col]):
            vals = [str(v) for v in ch["values"]]
        return CleaningOp(kind=s.kind, params={"column": col, "values": vals}, title=title, explanation=expl)
    if s.kind in ("negatives_to_missing", "to_numeric"):
        return CleaningOp(kind=s.kind, params={"column": col}, title=title, explanation=expl)
    if s.kind == "parse_dates":
        order = ch.get("order", "auto")
        fmt, _ = best_date_format(df[col], None if order in ("auto", "none") else order)
        if fmt is None:
            raise ValueError(f"No date format fits column '{col}'.")
        return CleaningOp(
            kind=s.kind,
            params={"column": col, "fmt": fmt},
            title=f"Parse '{col}' as dates with format {fmt}",
            explanation=expl,
        )
    if s.kind == "normalize_text":
        return CleaningOp(
            kind=s.kind, params={"column": col, "case": ch.get("case", "none")}, title=title, explanation=expl
        )
    if s.kind == "map_values":
        stripped = df[col].dropna().astype(str).str.strip()
        norm = stripped.str.replace(r"\s+", " ", regex=True)
        canonical = norm.groupby(norm.str.lower()).agg(lambda g: g.value_counts().index[0])
        mapping = {
            str(k): str(canonical[str(n).lower()])
            for k, n in zip(stripped, norm, strict=True)
            if str(k) != str(canonical[str(n).lower()])
        }
        shown = ", ".join(f"{k!r}→{v!r}" for k, v in sorted(mapping.items()))
        return CleaningOp(
            kind=s.kind,
            params={"column": col, "mapping": dict(sorted(mapping.items()))},
            title=f"Merge variants in '{col}': {shown[:200]}",
            explanation=expl,
        )
    if s.kind == "fill_missing":
        strat = ch.get("strategy", "mode")
        series = df[col]
        value: Any
        if strat == "mean":
            value = round(float(series.mean()), 6)
        elif strat == "median":
            value = float(series.median())
        elif strat == "mode":
            m = series.mode(dropna=True)
            value = _py(m.iloc[0]) if len(m) else None
            if isinstance(value, pd.Timestamp):
                raise ValueError("Mode imputation of dates is not supported; use a constant or drop rows.")
        else:
            const = ch.get("constant", "")
            value = float(const) if is_numeric(series) and str(const).strip() else str(const or "missing")
        if value is None:
            raise ValueError("Cannot compute a fill value for an empty column.")
        return CleaningOp(
            kind=s.kind,
            params={"column": col, "value": _py(value)},
            title=f"Fill missing '{col}' with {strat} = {value!r}",
            explanation=expl,
            learned=strat in ("mean", "median", "mode"),
        )
    if s.kind == "outliers":
        method, action = ch.get("method", "iqr"), ch.get("action", "clip")
        series = df[col].dropna().astype(float)
        lo, hi = iqr_bounds(series) if method == "iqr" else zscore_bounds(series)
        lo, hi = round(lo, 6), round(hi, 6)
        return CleaningOp(
            kind=s.kind,
            params={"column": col, "lower": lo, "upper": hi, "action": action},
            title=f"{action.capitalize()} outliers in '{col}' outside [{lo}, {hi}] ({method})",
            explanation=expl,
            learned=action == "clip",
        )
    raise ValueError(f"Unknown suggestion kind {s.kind}")


# ---------------------------------------------------------------- previews
def _col_summary(s: pd.Series) -> dict[str, Any]:
    d: dict[str, Any] = {"dtype": str(s.dtype), "missing": int(s.isna().sum()), "unique": int(s.nunique())}
    if is_numeric(s) and s.notna().any():
        d.update({"mean": round(float(s.mean()), 4), "min": float(s.min()), "max": float(s.max())})
    return d


def preview(df: pd.DataFrame, op: CleaningOp) -> dict[str, Any]:
    after = op.apply(df)
    col = op.params.get("column")
    res: dict[str, Any] = {
        "rows_before": len(df),
        "rows_after": len(after),
        "cols_before": df.shape[1],
        "cols_after": after.shape[1],
        "missing_before": int(df.isna().sum().sum()),
        "missing_after": int(after.isna().sum().sum()),
    }
    if col and col in df.columns:
        res["column_before"] = _col_summary(df[col])
        if col in after.columns:
            res["column_after"] = _col_summary(after[col])
    lost = (len(df) - len(after)) / len(df) if len(df) else 0.0
    res["row_loss_pct"] = round(100 * lost, 2)
    res["warning"] = (
        f"This step removes {res['row_loss_pct']}% of rows (more than {int(ROW_LOSS_WARN * 100)}%). Consider an alternative."
        if lost > ROW_LOSS_WARN
        else ""
    )
    return res


# ---------------------------------------------------------------- script export
def _load_code(opts: LoadOptions) -> str:
    if opts.file_type == "csv":
        call = (
            f"pd.read_csv(path, sep={opts.delimiter!r}, encoding={opts.encoding!r}, skiprows={opts.header_row}, "
            "header=0, low_memory=False, on_bad_lines='error')"
        )
    else:
        call = f"pd.read_excel(path, sheet_name={opts.sheet_name!r}, header={opts.header_row}, engine='openpyxl')"
    return f"def load(path):\n    df = {call}\n    df.columns = {list(opts.column_names)!r}\n    return df\n"


def generate_script(opts: LoadOptions, source_name: str, source_sha256: str, ops: list[CleaningOp]) -> str:
    used = {KERNELS[o.kind] for o in ops}
    helpers = [parse_numeric_text] if K.k_to_numeric in used else []
    parts = [
        "#!/usr/bin/env python3",
        '"""Reproducible cleaning script generated by InsightForge AI.',
        "",
        f"Source file: {source_name}",
        f"Source SHA-256: {source_sha256}",
        f"Generated: {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"Steps: {len(ops)}",
        "",
        "Usage: python clean_data.py <original file> [output.csv]",
        "Requires: pandas, numpy (openpyxl for .xlsx).",
        '"""',
        "",
        "import hashlib",
        "import re  # noqa: F401",
        "import sys",
        "",
        "import numpy as np  # noqa: F401",
        "import pandas as pd",
        "",
        "",
    ]
    for fn in helpers + [k for k in KERNELS.values() if k in used]:
        parts.append(inspect.getsource(fn))
        parts.append("")
    parts.append(_load_code(opts))
    parts.append("")
    body = ["def clean(df):"]
    for i, op in enumerate(ops, 1):
        body.append(f"    # Step {i}: {op.title.replace(chr(10), ' ')[:150]}")
        body.append(f"    {op.code()}")
    body.append("    return df")
    parts.append("\n".join(body))
    parts.append(
        f"""

def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "cleaned.csv"
    with open(src, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    if digest != {source_sha256!r}:
        print("WARNING: input file differs from the original used in InsightForge", file=sys.stderr)
    df = clean(load(src))
    df.to_csv(out, index=False)
    print(f"Wrote {{len(df)}} rows x {{df.shape[1]}} columns to {{out}}")


if __name__ == "__main__":
    main()
"""
    )
    return "\n".join(parts)
