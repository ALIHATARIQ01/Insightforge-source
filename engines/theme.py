"""InsightForge visual identity ("Forge" palette) shared by Plotly, matplotlib and the Streamlit CSS.

Categorical order was chosen by enumerating orderings with the dataviz palette validator (light mode, warm
paper surface #fbf9f6): worst adjacent colour-blind ΔE 17.2, normal-vision ΔE 18.3. The first three slots
also pass when every pair is visible (scatter / SPLOM colour caps at 3 groups). Amber is below 3:1 contrast,
so charts using it carry direct labels or a table view.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

SURFACE = "#fbf9f6"
SURFACE_2 = "#f3eee6"
INK = "#1f1b2e"
INK_2 = "#5b566b"
GRID = "#e6e0d6"

# Fixed categorical order (never cycled): indigo, ember, berry, amber, violet, teal, sky, moss
FORGE = ["#4f46e5", "#f0652f", "#c2185b", "#c98f00", "#8b5cf6", "#0f9d8a", "#2f80ed", "#4d8a1f"]
MAX_ALL_PAIRS = 3  # scatter-like charts colour at most 3 groups; more fold into "Other"
OTHER = "#9a94a8"

# Sequential (magnitude): one hue, light -> dark indigo.
SEQ = ["#ece9fd", "#c7c4f7", "#9f99f0", "#7a72ea", "#4f46e5", "#3a32b8", "#28228a"]
# Diverging (polarity): indigo <-> ember with a warm-gray neutral midpoint.
DIV = [[0.0, "#28228a"], [0.25, "#7a72ea"], [0.5, "#ece7df"], [0.75, "#f59a6c"], [1.0, "#b8410f"]]


def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        colorway=FORGE,
        font={"family": "Inter, 'Segoe UI', 'DejaVu Sans', sans-serif", "color": INK, "size": 13},
        title={"font": {"size": 16, "color": INK}, "x": 0.01, "xanchor": "left"},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        xaxis={
            "gridcolor": GRID,
            "linecolor": GRID,
            "zerolinecolor": GRID,
            "tickfont": {"color": INK_2},
            "title": {"font": {"color": INK_2}},
        },
        yaxis={
            "gridcolor": GRID,
            "linecolor": GRID,
            "zerolinecolor": GRID,
            "tickfont": {"color": INK_2},
            "title": {"font": {"color": INK_2}},
            "automargin": True,
        },
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": GRID, "font": {"color": INK, "size": 12}},
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": INK_2},
            "orientation": "h",
            "y": 1.0,
            "yanchor": "bottom",
            "x": 1,
            "xanchor": "right",
        },
        bargap=0.18,
        barcornerradius=4,
        margin={"l": 50, "r": 20, "t": 56, "b": 50},
        colorscale={"sequential": [[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)], "diverging": DIV},
    )
    return t


pio.templates["insightforge"] = _template()
TEMPLATE = "insightforge"

APP_CSS = f"""
<style>
.stApp {{ background: {SURFACE}; }}
section[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #1f1b2e 0%, #2b2347 100%); }}
section[data-testid="stSidebar"] * {{ color: #ece9f7 !important; }}
h1 {{ letter-spacing: -0.02em; }}
.if-hero {{ background: linear-gradient(120deg, #28228a 0%, #4f46e5 45%, #f0652f 100%); color: #fff;
  padding: 22px 26px; border-radius: 18px; margin-bottom: 14px; }}
.if-hero h2 {{ color: #fff; margin: 0 0 4px 0; font-size: 1.6rem; }}
.if-hero p {{ color: #f3f0ff; margin: 0; }}
.if-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 6px 0 16px; }}
.if-kpi {{ background: #fff; border: 1px solid {GRID}; border-radius: 14px; padding: 14px 16px; }}
.if-kpi .lbl {{ color: {INK_2}; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.06em; }}
.if-kpi .val {{ color: {INK}; font-size: 1.7rem; font-weight: 700; line-height: 1.2; }}
.if-kpi .sub {{ color: {INK_2}; font-size: 0.8rem; }}
.if-card {{ background: #fff; border: 1px solid {GRID}; border-left: 5px solid var(--accent); border-radius: 14px;
  padding: 14px 16px; margin-bottom: 10px; }}
.if-card .kind {{ font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.08em; color: {INK_2}; }}
.if-card .ttl {{ font-weight: 650; color: {INK}; margin: 2px 0 4px; }}
.if-card .txt {{ color: {INK}; }}
.if-chip {{ display: inline-block; background: {SURFACE_2}; color: {INK_2}; border-radius: 999px; padding: 1px 9px;
  font-size: 0.72rem; margin: 6px 6px 0 0; }}
.if-note {{ color: {INK_2}; font-size: 0.82rem; }}
</style>
"""

# Insight kinds: icon + label + accent (identity is never colour alone).
KIND_STYLE = {
    "finding": ("🔎", "Finding", FORGE[0]),
    "correlation": ("🔗", "Relationship", FORGE[4]),
    "quality": ("🧪", "Data quality", FORGE[1]),
    "target": ("🎯", "Target", FORGE[2]),
    "model": ("🤖", "Model", FORGE[5]),
    "limitation": ("⚠️", "Limitation", FORGE[3]),
}
