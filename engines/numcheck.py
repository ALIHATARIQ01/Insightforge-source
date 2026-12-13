"""Number checker: every number stated in generated text must be traceable to the facts pack.

A stated number x matches a fact value v when they agree at the precision x was written with (rounding
tolerance): "12.3%" matches 12.34 and "0.5" matches 0.47, but "0.6" does not match 0.47. An unsigned
number may restate a negative value's magnitude ("a correlation of 0.62" for -0.62); a negative number must
match a negative value. Percentages also match
fractions (45% ~ 0.45). Digits inside column names and fact ids are ignored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel

_NUM = re.compile(r"(?<![\w.])[-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.])[-−]?\d+(?:\.\d+)?%?")


class CheckResult(BaseModel):
    ok: bool
    numbers: list[str]
    unverified: list[str]


def collect_numbers(obj: Any) -> set[float]:
    """All numeric values in a nested structure, plus numbers written inside its strings."""
    out: set[float] = set()
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.add(float(obj))
    elif isinstance(obj, str):
        for raw in _NUM.findall(obj):
            out.add(parse_number(raw)[0])
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out |= collect_numbers(str(k)) | collect_numbers(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            out |= collect_numbers(v)
    return out


def parse_number(raw: str) -> tuple[float, int, bool]:
    """Return value, number of decimals written, and whether it was a percentage."""
    pct = raw.endswith("%")
    s = raw.rstrip("%").replace(",", "").replace("−", "-")
    decimals = len(s.split(".")[1]) if "." in s else 0
    return float(s), decimals, pct


def _matches(x: float, decimals: int, pct: bool, allowed: Iterable[float]) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    for v in allowed:
        base = [v] if x < 0 else [abs(v)]
        candidates = base + ([c * 100 for c in base] if (pct or abs(v) <= 1) else [])
        if any(abs(x - c) <= tol for c in candidates):
            return True
    return False


def strip_names(text: str, names: Iterable[str]) -> str:
    for n in sorted({n for n in names if n and re.search(r"[^\W\d_]", n)}, key=len, reverse=True):
        text = text.replace(n, " ")
    return re.sub(r"\b[FM]\d+\b", " ", text)  # fact ids such as F3 / M2


def check_text(text: str, facts: Any, names: Iterable[str] = ()) -> CheckResult:
    allowed = collect_numbers(facts)
    cleaned = strip_names(text, names)
    found = _NUM.findall(cleaned)
    bad = []
    for raw in found:
        x, dec, pct = parse_number(raw)
        if not _matches(x, dec, pct, allowed):
            bad.append(raw)
    return CheckResult(ok=not bad, numbers=found, unverified=bad)
