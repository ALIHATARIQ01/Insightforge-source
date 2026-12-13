"""PDF report builder (ReportLab). Every section tolerates missing inputs without crashing."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def _register_fonts() -> tuple[str, str]:
    try:
        pdfmetrics.registerFont(TTFont("DejaVu", str(_FONT_DIR / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
        return "DejaVu", "DejaVu-Bold"
    except Exception:  # pragma: no cover - fall back to built-in fonts
        return "Helvetica", "Helvetica-Bold"


FONT, BOLD = _register_fonts()
_ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=_ss["Heading1"], fontName=BOLD, fontSize=16, spaceAfter=8)
H2 = ParagraphStyle(
    "H2",
    parent=_ss["Heading2"],
    fontName=BOLD,
    fontSize=12.5,
    spaceBefore=10,
    spaceAfter=5,
    textColor=colors.HexColor("#1a365d"),
)
BODY = ParagraphStyle("Body", parent=_ss["BodyText"], fontName=FONT, fontSize=9.5, leading=13)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8, leading=10, textColor=colors.HexColor("#4a5568"))


def P(text: Any, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(escape(str(text)), style)


def bullets(items: list[str]) -> list[Paragraph]:
    return [P("• " + i) for i in items] or [P("None.", SMALL)]


def table(rows: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    data = [[Paragraph(escape(str(c)), SMALL) for c in r] for r in rows]
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#a0aec0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return t


def image(path: Path, width: float = 16 * cm) -> Image:
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * ih / iw)


def build_pdf(ctx: dict[str, Any], out: Path) -> Path:
    """ctx keys (all optional except project): project, dataset, profile, cleaning, eda, eda_charts, insights,
    automl, model_charts, limitations, recommendations, reproducibility."""
    s: list[Any] = []
    proj = ctx["project"]
    s.append(P("InsightForge AI — Analysis Report", H1))
    s.append(P(f"Project: {proj.get('name', '')}"))
    s.append(P(f"Generated: {ctx.get('generated', '')}", SMALL))

    s.append(P("1. Project overview", H2))
    plan = (proj.get("plan") or {}).get("plan") or {}
    s.append(P(f"Topic: {proj.get('topic', '')}"))
    if proj.get("plan", {}) and proj["plan"].get("language", "english") != "english":
        s.append(
            P(
                f"Detected language: {proj['plan']['language']}; English rendering: {proj['plan'].get('english_topic', '')}",
                SMALL,
            )
        )
    if plan:
        s.append(P(f"Objective: {plan.get('objective', '')} · Problem type: {plan.get('problem_type', '')}"))
    s.append(
        P(
            f"Target column: {proj.get('target') or 'none (exploration only)'} · Workflow mode: {proj.get('mode', '')}"
        )
    )

    s.append(P("2. Dataset information", H2))
    ds = ctx.get("dataset")
    if ds:
        rep = ds["report"]
        s.append(
            table(
                [
                    ["File", "Source", "License", "Rows × columns (original)", "SHA-256"],
                    [
                        ds["filename"],
                        ds["source"],
                        ds["license"],
                        f"{rep['n_rows']} × {rep['n_cols']}",
                        rep["sha256"][:16] + "…",
                    ],
                ],
                [3.5 * cm, 3 * cm, 3.5 * cm, 3 * cm, 4 * cm],
            )
        )
        s += [P(w, SMALL) for w in rep.get("warnings", [])]
    else:
        s.append(P("No dataset.", SMALL))

    s.append(P("3. Data quality assessment", H2))
    prof = ctx.get("profile")
    if prof:
        s.append(
            P(
                f"{prof['n_rows']} rows, {prof['n_cols']} columns, {prof['n_duplicate_rows']} duplicate rows, {prof['pct_rows_with_missing']}% of rows with missing values (original data)."
            )
        )
        rows = [["Column", "Type", "Missing %", "Unique", "Flags"]]
        for c in prof["columns"][:40]:
            flags = [
                k
                for k in (
                    "is_constant",
                    "is_near_constant",
                    "is_high_cardinality",
                    "is_mixed_type",
                    "numeric_as_text",
                )
                if c.get(k)
            ]
            if c.get("sentinels"):
                flags.append("sentinels")
            rows.append(
                [
                    c["name"],
                    c["semantic"],
                    c["pct_missing"],
                    c["n_unique"],
                    ", ".join(f.replace("is_", "") for f in flags),
                ]
            )
        s.append(table(rows, [4.5 * cm, 2.3 * cm, 2 * cm, 1.8 * cm, 6.4 * cm]))
        if len(prof["columns"]) > 40:
            s.append(P(f"Showing 40 of {len(prof['columns'])} columns.", SMALL))

    s.append(P("4. Cleaning operations", H2))
    steps = ctx.get("cleaning") or []
    if steps:
        s.append(
            table(
                [["#", "Status", "Operation"]] + [[h["position"], h["status"], h["title"]] for h in steps],
                [1 * cm, 2 * cm, 14 * cm],
            )
        )
        s.append(
            P(
                "Approved steps are exported as clean_data.py; replaying it on the original file reproduces the cleaned dataset (verified: "
                + str(ctx.get("script_verified", "not run"))
                + ").",
                SMALL,
            )
        )
    else:
        s.append(P("No cleaning steps were approved.", SMALL))

    s.append(P("5. Exploratory data analysis", H2))
    eda = ctx.get("eda")
    if eda:
        s += [P(n, SMALL) for n in eda.get("notes", [])]
        for title, path in ctx.get("eda_charts", []):
            s.append(KeepTogether([P(title, SMALL), image(path, 15 * cm)]))
    else:
        s.append(P("EDA was not run.", SMALL))

    s.append(P("6. Statistical findings", H2))
    ins = ctx.get("insights")
    if ins:
        src = (
            "LLM text verified against the facts pack"
            if ins["source"] == "llm"
            else "template sentences generated from computed facts (no LLM)"
        )
        s.append(
            P(
                f"Source: {src}{' (' + ins['provider'] + ': ' + ins['model'] + ')' if ins.get('model') else ''}.",
                SMALL,
            )
        )
        s += bullets([f"{i['title']}: {i['text']}" for i in ins["insights"]])
    else:
        s.append(P("Insights were not generated.", SMALL))

    s.append(P("7. Models tested and metrics", H2))
    am = ctx.get("automl")
    if am:
        pm = am["primary_metric"]
        rows = [["Model", "Status", f"CV {pm.upper()} (mean ± sd)", "Test metrics", "Time (s)"]]
        for m in am["models"]:
            cv = m["cv"].get(pm)
            rows.append(
                [
                    m["name"],
                    m["status"],
                    f"{cv['mean']:.4f} ± {cv['std']:.4f}" if cv else "—",
                    ", ".join(f"{k} {v:.3f}" for k, v in m["holdout"].items()),
                    m["fit_seconds"],
                ]
            )
        s.append(table(rows, [3.5 * cm, 2 * cm, 3.5 * cm, 6.5 * cm, 1.5 * cm]))
        s.append(P(am["recommendation"]))
        for w in am.get("warnings", []):
            s.append(P(w, SMALL))
        excluded = am["config"].get("exclude", [])
        s.append(P(f"Excluded features (leakage guard / user): {', '.join(excluded) or 'none'}.", SMALL))
        s.append(P("8. Feature importance", H2))
        for title, path in ctx.get("model_charts", []):
            s.append(KeepTogether([P(title, SMALL), image(path, 11 * cm)]))
        s.append(
            P(
                "Permutation importance measures how much the model relies on a feature; it is not a causal effect.",
                SMALL,
            )
        )
    else:
        s.append(P("No models were trained.", SMALL))

    s.append(P("9. Limitations", H2))
    s += bullets(ctx.get("limitations") or [])
    s.append(P("10. Recommendations", H2))
    s += bullets(ctx.get("recommendations") or [])
    s.append(P("11. Conclusion", H2))
    s.append(P(ctx.get("conclusion", "")))
    s.append(PageBreak())
    s.append(P("Appendix: reproducibility", H2))
    repro = ctx.get("reproducibility") or {}
    s.append(table([["Item", "Value"]] + [[k, v] for k, v in repro.items()], [5 * cm, 12 * cm]))
    s.append(Spacer(1, 6))
    s.append(
        P(
            "Generated by InsightForge AI. Every number in this report comes from code that ran on this dataset.",
            SMALL,
        )
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
        title="InsightForge AI report",
    )
    doc.build(s)
    return out
