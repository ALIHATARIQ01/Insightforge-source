"""Static PNG charts (matplotlib, Agg) drawn only from real analysis results, for the PDF and downloads."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from engines.automl import AutoMLResult  # noqa: E402
from engines.eda import EDAResult  # noqa: E402
from engines.theme import DIV, FORGE, INK_2, SEQ  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": plt.cycler(color=FORGE),
        "axes.edgecolor": INK_2,
    }
)
BLUE = FORGE[0]
_DIV_CMAP = LinearSegmentedColormap.from_list("forge_div", [(float(str(p)), str(c)) for p, c in DIV])
_SEQ_CMAP = LinearSegmentedColormap.from_list("forge_seq", SEQ)


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def eda_charts(df: pd.DataFrame, eda: EDAResult, out: Path) -> list[tuple[str, Path]]:
    out.mkdir(parents=True, exist_ok=True)
    charts: list[tuple[str, Path]] = []
    if eda.missing:
        miss = pd.Series(eda.missing).sort_values(ascending=False).head(20)
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.bar(miss.index.astype(str), miss.values, color=BLUE)
        ax.set_ylabel("% missing")
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        charts.append(("Missing values per column (%)", _save(fig, out / "missing.png")))
    num = [c for c in eda.numeric_summary if c in df.columns][:4]
    if num:
        fig, axes = plt.subplots(1, len(num), figsize=(1.9 * len(num) + 1, 2.6))
        for ax, c in zip(np.atleast_1d(axes), num, strict=False):
            ax.hist(df[c].dropna().astype(float), bins=30, color=BLUE)
            ax.set_title(str(c)[:25], fontsize=8)
        charts.append(("Distributions of numeric columns", _save(fig, out / "histograms.png")))
    if eda.spearman and len(eda.spearman) >= 2:
        cols = list(eda.spearman)[:15]
        m = pd.DataFrame(eda.spearman).loc[cols, cols].to_numpy(dtype=float)
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(m, cmap=_DIV_CMAP, vmin=-1, vmax=1)
        ax.set_xticks(range(len(cols)), [str(c)[:14] for c in cols], rotation=90, fontsize=7)
        ax.set_yticks(range(len(cols)), [str(c)[:14] for c in cols], fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman")
        charts.append(
            (
                "Spearman correlation heatmap (correlation is not causation)",
                _save(fig, out / "correlation.png"),
            )
        )
    return charts


def model_charts(res: AutoMLResult, out: Path) -> list[tuple[str, Path]]:
    out.mkdir(parents=True, exist_ok=True)
    charts: list[tuple[str, Path]] = []
    pm = res.primary_metric
    ms = [m for m in res.models if pm in m.cv]
    if ms:
        fig, ax = plt.subplots(figsize=(6, 2.8))
        ax.barh(
            [m.name for m in ms],
            [m.cv[pm]["mean"] for m in ms],
            xerr=[m.cv[pm]["std"] for m in ms],
            color=BLUE,
            capsize=3,
        )
        ax.set_xlabel(f"CV {pm.upper()} (mean ± sd)")
        ax.invert_yaxis()
        charts.append(("Model comparison", _save(fig, out / "models.png")))
    if res.importance:
        imp = res.importance[:12]
        fig, ax = plt.subplots(figsize=(6, 0.3 * len(imp) + 1))
        ax.barh(
            [str(i["feature"])[:30] for i in imp],
            [i["mean"] for i in imp],
            xerr=[i["std"] for i in imp],
            color=BLUE,
            capsize=2,
        )
        ax.invert_yaxis()
        ax.set_xlabel("Permutation importance (not causal)")
        charts.append((f"Permutation importance ({res.recommended})", _save(fig, out / "importance.png")))
    if res.confusion:
        cm = np.array(res.confusion)
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
        ax.imshow(cm, cmap=_SEQ_CMAP)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="black" if v < cm.max() / 2 else "white")
        ax.set_xticks(range(len(res.labels)), res.labels, fontsize=7)
        ax.set_yticks(range(len(res.labels)), res.labels, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        charts.append(("Confusion matrix (test set)", _save(fig, out / "confusion.png")))
    return charts
