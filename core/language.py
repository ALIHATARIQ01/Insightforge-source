"""Offline language detection (English / Urdu script / Roman Urdu) and a small keyword glossary.

Offline translation is NOT full translation: it only maps common analytics words so the rule-based
planner can work. With an LLM configured, the planner asks the LLM for a proper English rendering.
"""

from __future__ import annotations

import re
from typing import Literal

Language = Literal["english", "urdu", "roman_urdu"]

_ARABIC_SCRIPT = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")

# Frequent Roman Urdu function words (a word list, not a model).
_ROMAN_URDU_MARKERS = {
    "ka",
    "ki",
    "ke",
    "ko",
    "se",
    "mein",
    "main",
    "hai",
    "hain",
    "aur",
    "kya",
    "kaise",
    "kyun",
    "karna",
    "karne",
    "chahiye",
    "wala",
    "wali",
    "walay",
    "kitne",
    "kitna",
    "liye",
    "par",
    "bhi",
    "nahi",
    "ya",
    "jo",
    "kar",
    "hum",
    "mujhe",
    "apne",
    "logon",
    "gahak",
    "grahak",
    "qeemat",
}

# Glossary: Urdu (script) and Roman Urdu -> English keywords used by the rule-based planner.
GLOSSARY: dict[str, str] = {
    "گاہک": "customer",
    "صارف": "customer",
    "قیمت": "price",
    "فروخت": "sales",
    "پیشگوئی": "prediction",
    "پیش گوئی": "prediction",
    "چھوڑنا": "churn",
    "بیماری": "disease",
    "طلبا": "students",
    "طالب علم": "student",
    "نتائج": "results",
    "مکان": "house",
    "گھر": "house",
    "تنخواہ": "salary",
    "دھوکہ": "fraud",
    "قرض": "loan",
    "موسم": "weather",
    "بارش": "rainfall",
    "فصل": "crop",
    "پیداوار": "yield",
    "درجہ بندی": "classification",
    "تجزیہ": "analysis",
    "gahak": "customer",
    "grahak": "customer",
    "customer": "customer",
    "qeemat": "price",
    "keemat": "price",
    "farokht": "sales",
    "bikri": "sales",
    "peshgoi": "prediction",
    "chhorna": "churn",
    "chorna": "churn",
    "bimari": "disease",
    "beemari": "disease",
    "talba": "students",
    "nataij": "results",
    "makan": "house",
    "ghar": "house",
    "tankhwa": "salary",
    "tankhwah": "salary",
    "dhoka": "fraud",
    "qarz": "loan",
    "mausam": "weather",
    "barish": "rainfall",
    "fasal": "crop",
    "paidawar": "yield",
    "tajziya": "analysis",
}


def detect_language(text: str) -> Language:
    """Heuristic detection: Arabic-script characters -> Urdu; Roman Urdu marker words -> Roman Urdu."""
    if not text.strip():
        return "english"
    letters = [c for c in text if c.isalpha()]
    if letters and sum(bool(_ARABIC_SCRIPT.match(c)) for c in letters) / len(letters) > 0.3:
        return "urdu"
    words = re.findall(r"[a-zA-Z]+", text.lower())
    if words:
        hits = sum(w in _ROMAN_URDU_MARKERS for w in words)
        if hits >= 2 or (hits >= 1 and len(words) <= 4):
            return "roman_urdu"
    return "english"


def glossary_translate(text: str) -> str:
    """Keyword-level rendering into English for the offline planner (keeps unknown words)."""
    out = text
    for src in sorted(GLOSSARY, key=len, reverse=True):
        if _ARABIC_SCRIPT.search(src):
            out = out.replace(src, f" {GLOSSARY[src]} ")
        else:
            out = re.sub(rf"\b{re.escape(src)}\b", GLOSSARY[src], out, flags=re.IGNORECASE)
    out = _ARABIC_SCRIPT.sub(" ", out)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]*", out) if w.lower() not in _ROMAN_URDU_MARKERS]
    return " ".join(words).strip()
