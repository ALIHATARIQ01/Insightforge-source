"""Plotly figure builders for Auto-EDA, styled with the Forge theme (engines/theme.py).

Every figure is computed from the real data frame / EDA result; nothing is simulated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import gaussian_kde

from engines.eda import MAX_CATEGORIES, MAX_SCATTER_POINTS, ChartSpec, EDAResult
from engines.theme import DIV, FORGE, GRID, INK_2, MAX_ALL_PAIRS, OTHER, SEQ, SURFACE, TEMPLATE

SEQ_SCALE = [[i / (len(SEQ) - 1), c] for i, c in enumerate(SEQ)]


def _sample(df: pd.DataFrame, n: int = MAX_SCATTER_POINTS) -> pd.DataFrame:
    return df.sample(n, random_state=0) if len(df) > n else df


def _cap_classes(s: pd.Series, k: int = MAX_ALL_PAIRS) -> pd.Series:
    """Keep the k most frequent classes; fold the rest into 'Other' (colour is never cycled)."""
    s = s.astype(str).where(s.notna(), "(missing)")
    top = s.value_counts().index[:k]
    return s.where(s.isin(top), "Other")


def _class_colors(s: pd.Series) -> dict[str, str]:
    order = [v for v in s.value_counts().index if v != "Other"]
    m = {v: FORGE[i] for i, v in enumerate(order[: len(FORGE)])}
    m["Other"] = OTHER
    return m


def _cat_series(df: pd.DataFrame, c: str) -> pd.Series:
    return df[c].astype(str).where(df[c].notna(), "(missing)")


def type_treemap(df: pd.DataFrame, eda: EDAResult) -> go.Figure:
    from core.profiler import profile_dataset

    prof = profile_dataset(df)
    rows = [
        {"type": c.semantic, "column": c.name, "distinct": max(1, c.n_unique), "missing %": c.pct_missing}
        for c in prof.columns
    ]
    d = pd.DataFrame(rows)
    types = list(dict.fromkeys(d["type"]))
    fig = px.treemap(
        d,
        path=[px.Constant("dataset"), "type", "column"],
        values="distinct",
        color="type",
        color_discrete_map={"(?)": SURFACE, **{t: FORGE[i % len(FORGE)] for i, t in enumerate(types)}},
        hover_data={"missing %": True},
    )
    fig.update_traces(
        marker={"line": {"color": SURFACE, "width": 2}}, textinfo="label+value", root_color=SURFACE
    )
    return fig


def missing_bar(df: pd.DataFrame, eda: EDAResult) -> go.Figure:
    miss = pd.Series(eda.missing).sort_values()
    fig = go.Figure()
    for col, v in miss.items():
        fig.add_shape(type="line", x0=0, x1=v, y0=col, y1=col, line={"color": GRID, "width": 3})
    fig.add_trace(
        go.Scatter(
            x=miss.values,
            y=miss.index,
            mode="markers+text",
            marker={"size": 13, "color": FORGE[1]},
            text=[f"{v:.1f}%" for v in miss.values],
            textposition="middle right",
            hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="% of rows missing", height=max(260, 34 * len(miss) + 90), showlegend=False)
    return fig


def missing_matrix(df: pd.DataFrame, eda: EDAResult) -> go.Figure:
    step = max(1, len(df) // 300)
    sub = df.iloc[::step]
    cols = [c for c in df.columns][:60]
    z = sub[cols].isna().to_numpy().astype(int)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[str(c) for c in cols],
            y=list(range(len(sub))),
            colorscale=[[0, "#ece9fd"], [1, "#28228a"]],
            showscale=False,
            xgap=1,
            hovertemplate="column %{x}<br>row #%{y}<br>missing: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis={"title": "row (sampled)", "autorange": "reversed", "showticklabels": False}, height=380
    )
    return fig


def histogram(df: pd.DataFrame, c: str) -> go.Figure:
    s = df[c].dropna().astype(float)
    fig = go.Figure(
        go.Histogram(
            x=s,
            nbinsx=40,
            marker={"color": FORGE[0], "line": {"color": SURFACE, "width": 1}},
            name="rows",
            hovertemplate="%{x}<br>%{y} rows<extra></extra>",
        )
    )
    if len(s) > 5 and s.std() > 0:
        xs = np.linspace(s.min(), s.max(), 200)
        dens = gaussian_kde(s)(xs)
        width = (s.max() - s.min()) / 40
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=dens * len(s) * width,
                mode="lines",
                line={"color": FORGE[1], "width": 2.5},
                name="smoothed (KDE)",
            )
        )
    fig.add_vline(
        x=float(s.median()),
        line={"color": INK_2, "dash": "dot", "width": 1.5},
        annotation_text=f"median {s.median():.3g}",
        annotation_font_color=INK_2,
    )
    fig.update_layout(xaxis_title=c, yaxis_title="rows", bargap=0.04)
    return fig


def violin(df: pd.DataFrame, c: str) -> go.Figure:
    s = df[c].dropna().astype(float)
    fig = go.Figure(
        go.Violin(
            x=s,
            orientation="h",
            box_visible=True,
            meanline_visible=True,
            points="outliers",
            name=c,
            fillcolor="rgba(139,92,246,0.35)",
            line_color=FORGE[4],
            marker={"color": FORGE[1], "size": 6},
        )
    )
    fig.update_layout(showlegend=False, xaxis_title=c, yaxis={"showticklabels": False}, height=300)
    return fig


def ecdf(df: pd.DataFrame, c: str) -> go.Figure:
    s = np.sort(df[c].dropna().astype(float).to_numpy())
    y = np.arange(1, len(s) + 1) / len(s)
    fig = go.Figure(
        go.Scatter(
            x=s,
            y=y,
            mode="lines",
            line={"shape": "hv", "color": FORGE[5], "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(15,157,138,0.12)",
            hovertemplate="≤ %{x:.4g}: %{y:.0%} of rows<extra></extra>",
        )
    )
    for q in (0.25, 0.5, 0.75):
        v = float(np.quantile(s, q))
        fig.add_annotation(
            x=v,
            y=q,
            text=f"P{int(q * 100)} = {v:.3g}",
            showarrow=True,
            arrowcolor=INK_2,
            font={"color": INK_2, "size": 11},
        )
    fig.update_layout(xaxis_title=c, yaxis={"title": "share of rows", "tickformat": ".0%"})
    return fig


def ridgeline(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(cols):
        s = df[c].dropna().astype(float)
        if s.std() == 0 or len(s) < 3:
            continue
        z = (s - s.mean()) / s.std()
        fig.add_trace(
            go.Violin(
                x=z.clip(-4, 4),
                name=str(c),
                side="positive",
                orientation="h",
                width=1.8,
                points=False,
                line_color=FORGE[i % len(FORGE)],
                fillcolor=FORGE[i % len(FORGE)],
                opacity=0.55,
                meanline_visible=True,
            )
        )
    fig.update_layout(
        showlegend=False,
        xaxis={"title": "standard deviations from the column mean (clipped at ±4)", "zeroline": True},
        height=max(320, 42 * len(cols) + 120),
        violingap=0,
        violinmode="overlay",
    )
    return fig


def lollipop(df: pd.DataFrame, c: str) -> go.Figure:
    vc = _cat_series(df, c).value_counts().head(MAX_CATEGORIES).sort_values()
    fig = go.Figure()
    for k, v in vc.items():
        fig.add_shape(type="line", x0=0, x1=v, y0=k, y1=k, line={"color": GRID, "width": 3})
    share = 100 * vc / len(df)
    fig.add_trace(
        go.Scatter(
            x=vc.values,
            y=[str(k) for k in vc.index],
            mode="markers+text",
            marker={"size": 13, "color": FORGE[0]},
            text=[f"{n:,} · {p:.1f}%" for n, p in zip(vc.values, share, strict=True)],
            textposition="middle right",
            hovertemplate="%{y}: %{x} rows<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis={"title": "rows", "range": [0, float(vc.max()) * 1.35]},
        height=max(260, 28 * len(vc) + 100),
        showlegend=False,
    )
    return fig


def treemap(df: pd.DataFrame, c: str) -> go.Figure:
    vc = _cat_series(df, c).value_counts()
    colors = [FORGE[i] if i < len(FORGE) else OTHER for i in range(len(vc))]
    fig = go.Figure(
        go.Treemap(
            labels=[str(k) for k in vc.index],
            parents=[""] * len(vc),
            values=vc.values,
            marker={"colors": colors, "line": {"color": SURFACE, "width": 3}},
            texttemplate="<b>%{label}</b><br>%{value:,} rows<br>%{percentRoot:.1%}",
            textfont={"color": "#ffffff"},
        )
    )
    fig.update_layout(margin={"l": 6, "r": 6, "t": 50, "b": 6})
    return fig


def sunburst(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    d = pd.DataFrame({c: _cat_series(df, c) for c in cols})
    d["rows"] = 1
    d = d.groupby(cols, as_index=False)["rows"].sum()
    first = list(d.groupby(cols[0])["rows"].sum().sort_values(ascending=False).index)
    fig = px.sunburst(
        d,
        path=cols,
        values="rows",
        color=cols[0],
        color_discrete_map={v: FORGE[i] if i < len(FORGE) else OTHER for i, v in enumerate(first)},
    )
    fig.update_traces(
        marker={"line": {"color": SURFACE, "width": 2}},
        insidetextorientation="radial",
        texttemplate="%{label}<br>%{percentRoot:.0%}",
    )
    return fig


def heatmap(eda: EDAResult, cols: list[str]) -> go.Figure:
    m = pd.DataFrame(eda.spearman).loc[cols, cols].to_numpy(dtype=float)
    mask = np.triu(np.ones_like(m, dtype=bool), k=1)
    z = np.where(mask, np.nan, m)
    text = np.where(mask, "", np.vectorize(lambda v: f"{v:.2f}")(m))
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=cols,
            y=cols,
            zmin=-1,
            zmax=1,
            colorscale=DIV,
            text=text,
            texttemplate="%{text}",
            xgap=2,
            ygap=2,
            colorbar={"title": "ρ"},
            hovertemplate="%{y} × %{x}: ρ = %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis={"autorange": "reversed"}, height=max(380, 26 * len(cols) + 160), plot_bgcolor=SURFACE
    )
    return fig


def splom(df: pd.DataFrame, cols: list[str], target: str | None) -> go.Figure:
    d = _sample(df[cols + ([target] if target else [])].dropna(subset=cols))
    if target:
        cls = _cap_classes(d[target])
        cmap = _class_colors(cls)
        fig = go.Figure()
        for k in cmap:
            part = d[cls == k]
            if part.empty:
                continue
            fig.add_trace(
                go.Splom(
                    dimensions=[{"label": c, "values": part[c]} for c in cols],
                    name=str(k),
                    showupperhalf=False,
                    marker={
                        "color": cmap[k],
                        "size": 5,
                        "opacity": 0.6,
                        "line": {"color": SURFACE, "width": 0.5},
                    },
                    diagonal_visible=False,
                )
            )
    else:
        fig = go.Figure(
            go.Splom(
                dimensions=[{"label": c, "values": d[c]} for c in cols],
                showupperhalf=False,
                diagonal_visible=False,
                marker={"color": FORGE[0], "size": 5, "opacity": 0.5},
            )
        )
    fig.update_layout(height=560, dragmode="select")
    return fig


def density(df: pd.DataFrame, a: str, b: str) -> go.Figure:
    d = _sample(df[[a, b]].dropna())
    fig = go.Figure(
        go.Histogram2dContour(
            x=d[a],
            y=d[b],
            colorscale=SEQ_SCALE,
            contours={"coloring": "fill", "showlines": False},
            ncontours=14,
            showscale=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d[a],
            y=d[b],
            mode="markers",
            marker={"color": FORGE[1], "size": 4, "opacity": 0.45},
            hovertemplate=f"{a}: %{{x}}<br>{b}: %{{y}}<extra></extra>",
            name="rows",
        )
    )
    fig.update_layout(xaxis_title=a, yaxis_title=b, showlegend=False)
    return fig


def scatter(df: pd.DataFrame, a: str, b: str) -> go.Figure:
    d = _sample(df[[a, b]].dropna())
    return go.Figure(
        go.Scatter(x=d[a], y=d[b], mode="markers", marker={"color": FORGE[0], "size": 6, "opacity": 0.55})
    ).update_layout(xaxis_title=a, yaxis_title=b)


def timeline(df: pd.DataFrame, c: str) -> go.Figure:
    s = df[c].dropna()
    span_days = (s.max() - s.min()).days if len(s) else 0
    freq = "D" if span_days <= 90 else ("W" if span_days <= 730 else "M")
    counts = s.dt.to_period(freq).value_counts().sort_index()
    x = counts.index.to_timestamp()
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=counts.values,
            mode="lines",
            line={"color": FORGE[0], "width": 2.5, "shape": "spline"},
            fill="tozeroy",
            fillcolor="rgba(79,70,229,0.15)",
            hovertemplate="%{x|%Y-%m-%d}: %{y} records<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis_title=f"records per {'day' if freq == 'D' else 'week' if freq == 'W' else 'month'}"
    )
    return fig


def violin_by_target(df: pd.DataFrame, c: str, t: str) -> go.Figure:
    cls = _cap_classes(df[t], 8)
    cmap = _class_colors(cls)
    fig = go.Figure()
    for k in cmap:
        vals = df.loc[cls == k, c].dropna()
        if len(vals):
            fig.add_trace(
                go.Violin(
                    y=vals,
                    name=str(k),
                    box_visible=True,
                    meanline_visible=True,
                    points=False,
                    line_color=cmap[k],
                    fillcolor=cmap[k],
                    opacity=0.55,
                )
            )
    fig.update_layout(xaxis_title=t, yaxis_title=c, showlegend=False)
    return fig


def stack_by_target(df: pd.DataFrame, c: str, t: str) -> go.Figure:
    tab = pd.crosstab(_cat_series(df, c), _cap_classes(df[t], 8), normalize="index")
    top = _cat_series(df, c).value_counts().index[:MAX_CATEGORIES]
    tab = tab.loc[[i for i in top if i in tab.index]]
    cmap = _class_colors(_cap_classes(df[t], 8))
    fig = go.Figure()
    for k in [k for k in cmap if k in tab.columns]:
        fig.add_trace(
            go.Bar(
                y=tab.index.astype(str),
                x=tab[k],
                name=str(k),
                orientation="h",
                marker={"color": cmap[k], "line": {"color": SURFACE, "width": 2}},
                text=[f"{v:.0%}" if v >= 0.08 else "" for v in tab[k]],
                textposition="inside",
                insidetextfont={"color": "#ffffff"},
                hovertemplate=f"{c}=%{{y}}<br>{t}={k}: %{{x:.1%}}<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        xaxis={"tickformat": ".0%", "title": f"share of rows within each {c}"},
        height=max(280, 30 * len(tab) + 140),
    )
    return fig


def parallel_categories(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    t = cols[-1]
    d = pd.DataFrame({c: _cat_series(df, c) for c in cols})
    cls = _cap_classes(d[t], 8)
    cmap = _class_colors(cls)
    keys = list(cmap)
    codes = cls.map({k: i for i, k in enumerate(keys)}).to_numpy()
    scale = (
        [[i / max(1, len(keys) - 1), cmap[k]] for i, k in enumerate(keys)]
        if len(keys) > 1
        else [[0, cmap[keys[0]]], [1, cmap[keys[0]]]]
    )
    fig = go.Figure(
        go.Parcats(
            dimensions=[{"label": c, "values": d[c]} for c in cols],
            line={"color": codes, "colorscale": scale, "shape": "hspline"},
            hoveron="color",
            arrangement="freeform",
            labelfont={"size": 13},
            tickfont={"color": INK_2},
        )
    )
    fig.update_layout(height=440)
    return fig


def radar(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    t, feats = cols[-1], cols[:-1]
    X = df[feats].astype(float)
    z = (X - X.mean()) / X.std().replace(0, np.nan)
    cls = _cap_classes(df[t])
    cmap = _class_colors(cls)
    fig = go.Figure()
    for k in cmap:
        m = z[cls == k].mean()
        if m.isna().all():
            continue
        fig.add_trace(
            go.Scatterpolar(
                r=list(m.values) + [m.values[0]],
                theta=feats + [feats[0]],
                name=str(k),
                fill="toself",
                line={"color": cmap[k], "width": 2},
                opacity=0.6,
            )
        )
    fig.update_layout(
        polar={
            "bgcolor": SURFACE,
            "radialaxis": {"gridcolor": GRID, "tickfont": {"color": INK_2}},
            "angularaxis": {"gridcolor": GRID},
        },
        height=460,
    )
    return fig


def build_figure(df: pd.DataFrame, spec: ChartSpec, eda: EDAResult) -> go.Figure:
    c = spec.columns
    k = spec.kind
    builders = {
        "type_treemap": lambda: type_treemap(df, eda),
        "missing_bar": lambda: missing_bar(df, eda),
        "missing_matrix": lambda: missing_matrix(df, eda),
        "histogram": lambda: histogram(df, c[0]),
        "violin": lambda: violin(df, c[0]),
        "ecdf": lambda: ecdf(df, c[0]),
        "ridgeline": lambda: ridgeline(df, c),
        "lollipop": lambda: lollipop(df, c[0]),
        "treemap": lambda: treemap(df, c[0]),
        "sunburst": lambda: sunburst(df, c),
        "heatmap": lambda: heatmap(eda, c),
        "splom": lambda: splom(
            df, [x for x in c if x != eda.target], eda.target if eda.target in c else None
        ),
        "density": lambda: density(df, c[0], c[1]),
        "scatter": lambda: scatter(df, c[0], c[1]),
        "timeline": lambda: timeline(df, c[0]),
        "violin_by_target": lambda: violin_by_target(df, c[0], c[1]),
        "stack_by_target": lambda: stack_by_target(df, c[0], c[1]),
        "parallel_categories": lambda: parallel_categories(df, c),
        "radar": lambda: radar(df, c),
    }
    fig = builders[k]()
    fig.update_layout(template=TEMPLATE, title=spec.title)
    if "height" not in fig.layout or fig.layout.height is None:
        fig.update_layout(height=400)
    return fig
