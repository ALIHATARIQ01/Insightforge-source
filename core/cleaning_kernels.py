"""Cleaning kernels: the ONLY code that transforms data in the cleaning assistant.

Each kernel is copied verbatim into the exported script (inspect.getsource), so the app and the script run
identical code and replaying the script reproduces the cleaned dataset exactly. Kernels must be pure
functions of (df, literal params), use only pandas/numpy/re, and never mutate their input.
"""

from __future__ import annotations

import pandas as pd

from core.parsing import parse_numeric_text


def k_drop_duplicates(df: pd.DataFrame, subset: list[str] | None = None, keep: str = "first") -> pd.DataFrame:
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)  # type: ignore[call-overload]


def k_fill_missing(df: pd.DataFrame, column: str, value: object) -> pd.DataFrame:
    out = df.copy()
    out[column] = out[column].fillna(value)  # type: ignore[arg-type]
    return out


def k_to_numeric(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.copy()
    out[column] = parse_numeric_text(out[column])
    return out


def k_parse_dates(df: pd.DataFrame, column: str, fmt: str) -> pd.DataFrame:
    out = df.copy()
    out[column] = pd.to_datetime(out[column].astype("string").str.strip(), format=fmt, errors="coerce")
    return out


def k_normalize_text(df: pd.DataFrame, column: str, case: str = "none") -> pd.DataFrame:
    out = df.copy()
    s = out[column].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    if case == "lower":
        s = s.str.lower()
    elif case == "title":
        s = s.str.title()
    out[column] = s.astype(object).where(s.notna(), None)
    return out


def k_values_to_missing(df: pd.DataFrame, column: str, values: list[object]) -> pd.DataFrame:
    out = df.copy()
    s = out[column]
    if pd.api.types.is_numeric_dtype(s):
        mask = s.isin([v for v in values if isinstance(v, (int, float))])
    else:
        mask = s.astype("string").str.strip().isin([str(v) for v in values]).fillna(False)
    out[column] = s.mask(mask.to_numpy())
    return out


def k_negatives_to_missing(df: pd.DataFrame, column: str) -> pd.DataFrame:
    out = df.copy()
    out[column] = out[column].mask(out[column] < 0)
    return out


def k_outliers(df: pd.DataFrame, column: str, lower: float, upper: float, action: str) -> pd.DataFrame:
    s = df[column]
    if action == "clip":
        out = df.copy()
        out[column] = s.clip(lower, upper)
        return out
    inside = s.isna() | ((s >= lower) & (s <= upper))
    if action == "remove":
        return df[inside.to_numpy()].reset_index(drop=True)
    out = df.copy()
    out[f"{column}_outlier_flag"] = ~inside
    return out


def k_map_values(df: pd.DataFrame, column: str, mapping: dict[str, str]) -> pd.DataFrame:
    out = df.copy()
    s = out[column]
    key = s.astype("string").str.strip()
    mapped = key.map(mapping)
    out[column] = s.where(mapped.isna().to_numpy(), mapped.astype(object))
    return out


def k_drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df.drop(columns=columns)


def k_drop_missing_rows(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df.dropna(subset=columns).reset_index(drop=True)
