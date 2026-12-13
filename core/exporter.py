"""Safe exports: spreadsheet formula-injection neutralisation, UTF-8 (optionally with BOM), XLSX."""

from __future__ import annotations

import io

import pandas as pd

DANGEROUS_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def neutralize_formulas(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Prefix text cells that a spreadsheet would treat as a formula with a single quote."""
    out = df.copy()
    changed = 0
    for c in out.columns:
        s = out[c]
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            txt = s.astype("string")
            mask = (
                txt.str.startswith(DANGEROUS_PREFIXES).fillna(False).to_numpy()
                & s.map(lambda v: isinstance(v, str)).to_numpy()
            )
            if mask.any():
                changed += int(mask.sum())
                out[c] = s.astype(object)
                out.loc[mask, c] = "'" + txt[mask]
    return out, changed


def to_csv_bytes(df: pd.DataFrame, bom: bool = True, safe: bool = True) -> bytes:
    data = neutralize_formulas(df)[0] if safe else df
    return data.to_csv(index=False).encode("utf-8-sig" if bom else "utf-8")


def to_xlsx_bytes(df: pd.DataFrame, safe: bool = True) -> bytes:
    data = neutralize_formulas(df)[0] if safe else df
    data = data.copy()
    for c in data.columns:  # Excel cannot store timezone-aware datetimes
        if isinstance(data[c].dtype, pd.DatetimeTZDtype):
            data[c] = data[c].dt.tz_localize(None)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        data.to_excel(xw, index=False, sheet_name="cleaned")
    return buf.getvalue()
