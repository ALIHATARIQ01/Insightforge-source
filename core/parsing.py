"""Value parsers shared by the profiler and the cleaner.

The functions marked SCRIPT_HELPER are copied verbatim (via inspect.getsource) into the exported cleaning
script, so the app and the script run exactly the same code. Keep them self-contained (pd/np/re only).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DATE_FORMATS = [
    "%Y-%m-%d",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d",
    "%d/%m/%Y",
    "%m/%d/%Y",
    "%d-%m-%Y",
    "%m-%d-%Y",
    "%d.%m.%Y",
    "%d/%m/%Y %H:%M",
    "%m/%d/%Y %H:%M",
    "%d/%m/%y",
    "%m/%d/%y",
    "%d-%b-%Y",
    "%d %b %Y",
    "%b %d, %Y",
]
_DMY_RE = re.compile(r"^\s*(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})")
STRING_SENTINELS = [
    "-",
    "--",
    "?",
    "missing",
    "unknown",
    "Unknown",
    "MISSING",
    "not available",
    "na",
    "none",
    "N.A.",
    "n.a.",
]
NUMERIC_SENTINELS = [-999, -9999, -99999, 999999, 9999999]


def parse_numeric_text(s: pd.Series) -> pd.Series:  # SCRIPT_HELPER
    """Parse numbers stored as text: currency symbols, thousands separators, %, (negatives), spaces."""
    t = s.astype("string").str.strip()
    neg = t.str.match(r"^\(.*\)$", na=False)
    t = t.str.replace(r"^\((.*)\)$", r"\1", regex=True)
    t = t.str.replace(r"(?i)^(rs\.?|pkr|usd|eur|gbp|inr)\s*", "", regex=True)
    t = t.str.replace(r"[$€£¥₹₨%\s ]", "", regex=True)
    t = t.str.replace(r"(?<=\d),(?=\d{3}(\D|$))", "", regex=True)
    out = pd.to_numeric(t, errors="coerce").astype("float64")
    out[neg.fillna(False).to_numpy()] = -out[neg.fillna(False).to_numpy()]
    return out


def numeric_text_ratio(s: pd.Series) -> float:
    nonnull = s.dropna()
    if nonnull.empty:
        return 0.0
    return float(parse_numeric_text(nonnull).notna().mean())


def date_order(s: pd.Series) -> str:
    """'dayfirst', 'monthfirst', 'ambiguous' for d/m vs m/d patterns, else 'none'."""
    vals = s.dropna().astype(str).head(5000)
    m = vals.str.extract(_DMY_RE)
    m = m.dropna()
    if len(m) < max(1, 0.8 * len(vals)):
        return "none"
    a, b = m[0].astype(int), m[1].astype(int)
    day_first = bool((a > 12).any() and (b <= 12).all())
    month_first = bool((b > 12).any() and (a <= 12).all())
    if day_first:
        return "dayfirst"
    if month_first:
        return "monthfirst"
    if (a <= 12).all() and (b <= 12).all():
        return "ambiguous"
    return "none"


def best_date_format(s: pd.Series, order: str | None = None) -> tuple[str | None, float]:
    """Pick the explicit format with the highest parse rate (respecting a chosen day/month order)."""
    vals = s.dropna().astype(str).str.strip()
    if vals.empty:
        return None, 0.0
    sample = vals.head(2000)
    best: tuple[str | None, float] = (None, 0.0)
    for fmt in DATE_FORMATS:
        if order == "dayfirst" and fmt.startswith(("%m/", "%m-")):
            continue
        if order == "monthfirst" and fmt.startswith(("%d/", "%d-", "%d.")):
            continue
        rate = float(pd.to_datetime(sample, format=fmt, errors="coerce").notna().mean())
        if rate > best[1]:
            best = (fmt, rate)
    return best


def is_numeric_sentinel(v: float) -> bool:
    return bool(np.isfinite(v)) and v in NUMERIC_SENTINELS
