"""Tables (.tex / .md / .csv) and figures (.pdf / .png, each with a CSV twin)."""
from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Colours: reference palette of the dataviz method (validated: categorical slots 1-3 all-pairs, light; ordinal blue
# ramp 250-650). Light mode only (print). Slots 2-3 sit below 3:1 on white -> every figure is direct-labelled
# and has a CSV twin + table.
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SLOT = ["#257de0", "#f47230", "#00b894"]
ORDINAL = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]
REF = "#9c9c9c"                                        # reference lines (baseline): neutral, labelled directly

# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def tex_escape(s: object) -> str:
    """LaTeX-safe text of a table cell or caption."""
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("±", r"$\pm$"), ("Δ", r"$\Delta$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("→", r"$\rightarrow$")):
        s = s.replace(a, b)
    return s


def write_table(out: Path, name: str, cols: list[str], rows: list[list], caption: str, md_parts: list[str]) -> None:
    """rows: list of lists (already formatted strings) -> tables/<name>.{csv,md,tex}; markdown also into report.md."""
    d = out / "tables"
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    md = [f"| {' | '.join(cols)} |", "|" + "|".join("---" for _ in cols) + "|"]
    md += [f"| {' | '.join(str(c) for c in r)} |" for r in rows]
    (d / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{l" + "r" * (len(cols) - 1) + "}",
           r"\toprule", " & ".join(tex_escape(c) for c in cols) + r" \\", r"\midrule"]
    tex += [" & ".join(tex_escape(c) for c in r) + r" \\" for r in rows]
    tex += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{tex_escape(caption)}}}", rf"\label{{tab:{name}}}",
            r"\end{table}"]
    (d / f"{name}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    md_parts += [f"### {caption}", "", *md, ""]

# --------------------------------------------------------------------------- #
# Figures (dataviz method: thin marks, hairline grid, direct labels, legend for >= 2 series)
# --------------------------------------------------------------------------- #
def setup_mpl() -> ModuleType | None:
    """Configured matplotlib.pyplot (Agg backend), or None if matplotlib is not installed (figures are then skipped)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> figures skipped (pip install matplotlib in env-slt to get them)")
        return None
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-", "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False, "legend.fontsize": 8,
        "legend.labelcolor": INK2, "lines.linewidth": 1.6, "lines.markersize": 5.5, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save_fig(plt: ModuleType, fig: Figure, out: Path, name: str, cols: list[str], rows: list[list],
             figures: list[str]) -> None:
    """Place the queued line labels, write figures/<name>.{pdf,png} + the CSV twin, and record the figure's name."""
    for ax in fig.axes:                                   # limits are final now: place the queued end labels
        label_ends(ax)
    d = out / "figures"
    d.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(d / f"{name}.{ext}", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    with open(d / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    figures.append(name)


def line(ax: Axes, xs: Iterable[float], ys: Iterable[float | None], color: str, label: str | None = None,
         marker: str | None = "o", end_label: str | None = None, lw: float = 1.6, z: float = 3) -> None:
    """Thin line + ringed markers; the end label is queued on the axis and placed by label_ends()."""
    pts = sorted((x, y) for x, y in zip(xs, ys) if y is not None)
    if not pts:
        return
    x, y = zip(*pts)
    ax.plot(x, y, color=color, lw=lw, marker=marker, markeredgecolor=SURFACE, markeredgewidth=1.0, label=label,
            zorder=z)
    if end_label:
        if not hasattr(ax, "_end_labels"):
            ax._end_labels = []
        ax._end_labels.append((x[-1], y[-1], end_label))


def label_ends(ax: Axes, min_gap: float = 0.07) -> None:
    """Direct labels at line ends. Labels closer than min_gap (share of the y range) form a cluster that is spaced
    evenly and centred on its lines' end values, so each label stays next to its own line. Room for the labels is
    reserved inside the axes (right margin), so they never run into a neighbouring panel."""
    items = sorted(getattr(ax, "_end_labels", []), key=lambda t: t[1])
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap
    clusters = [[it] for it in items]

    def place(c):
        mid = sum(t[1] for t in c) / len(c)
        return [mid + (k - (len(c) - 1) / 2) * gap for k in range(len(c))]

    merged = True
    while merged:
        merged = False
        for i in range(len(clusters) - 1):
            if place(clusters[i])[-1] + gap > place(clusters[i + 1])[0]:
                clusters[i:i + 2] = [clusters[i] + clusters[i + 1]]
                merged = True
                break
    x0, x1 = ax.get_xlim()
    if ax.get_xscale() == "log":
        ax.set_xlim(x0, x1 * (x1 / x0) ** 0.16)
    else:
        ax.set_xlim(x0, x1 + 0.16 * (x1 - x0))
    for c in clusters:
        ys = place(c)
        shift = max(0.0, ys[-1] - (hi - gap / 2)) - max(0.0, (lo + gap / 2) - ys[0])
        for (x, _, text), ly in zip(c, ys):
            ax.annotate(text, (x, ly - shift), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5,
                        color=INK2, annotation_clip=False)
    ax.set_ylim(lo, hi)
    ax._end_labels = []


def ref_line(ax: Axes, y: float | None, text: str) -> None:
    """Labelled horizontal reference line (nothing if y is None)."""
    if y is None:
        return
    ax.axhline(y, color=REF, lw=1.0, zorder=1)
    ax.annotate(text, (0.01, y), xycoords=("axes fraction", "data"), xytext=(0, 3), textcoords="offset points",
                fontsize=7, color=INK2, va="bottom")
