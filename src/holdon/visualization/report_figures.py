"""Summary figures for the final report, drawn from the Markdown tables in ``results/tables/``.

Each track keeps the colour it has in the timelines and the overlay video
(``holdon.visualization.timeline.TRACK_COLORS``); Track 2 v3 is a darker blue. Text, axes and box outlines
are black, grid lines light gray; bars carry their values as labels, so no series is told by colour alone. Every number comes from a table written by the evaluation scripts; nothing is
recomputed here.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from holdon.visualization.timeline import TRACK_COLORS  # noqa: E402

# Series colours in a fixed order (never cycled): Track 1, Track 2 v1 (and v2), Track 2 v3, Track 3.
TRACK2_V3_COLOR = "#2c4fa0"
SERIES_COLORS = (TRACK_COLORS["Track 1"], TRACK_COLORS["Track 2"], TRACK2_V3_COLOR, TRACK_COLORS["Track 3"])
TINT = 0.82  # how far the pipeline diagram's track boxes are blended towards white
TIOU_LABELS = ("> 0", "≥ 0.3", "≥ 0.5")

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": "0.85",
    "grid.linewidth": 0.5,
    "axes.axisbelow": True,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


# ---------------------------------------------------------------------------- table parsing


def read_md_tables(path: str | Path) -> list[list[dict[str, str]]]:
    """Return every pipe table of a Markdown file as a list of rows (header -> cell), bold marks removed."""
    tables: list[list[dict[str, str]]] = []
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
            if header is None:
                header = cells
            elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append(dict(zip(header, cells)))
        elif header is not None:
            tables.append(rows)
            header, rows = None, []
    return tables


def find_row(table: Sequence[dict[str, str]], label: str) -> dict[str, str]:
    """The row of ``table`` whose first cell equals ``label``."""
    for row in table:
        if next(iter(row.values())) == label:
            return row
    raise KeyError(f"no row {label!r}")


def prf(cell: str) -> tuple[float, float, float]:
    """Parse a ``P / R / F1`` cell into three floats."""
    p, r, f = (float(x) for x in cell.split("/"))
    return p, r, f


def f1_triplet(row: dict[str, str]) -> list[float]:
    """F1 at tIoU > 0, >= 0.3 and >= 0.5 from a row with ``P / R / F1 @...`` columns."""
    cols = [k for k in row if k.startswith("P / R / F1")]
    return [prf(row[c])[2] for c in cols[:3]]


# ---------------------------------------------------------------------------- figures


def save_figure(fig: Figure, path: str | Path) -> None:
    """Save a report figure at 300 dpi; fonts are resolved at draw time, so the style is applied here too."""
    with plt.rc_context(STYLE):
        fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _bar_labels(ax, bars, fmt: str = "{:.3f}", fontsize: float = 6.5) -> None:
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                    fontsize=fontsize, rotation=90)


def plot_track_comparison(wayup: dict[str, list[float]], kilter: dict[str, list[float]],
                          false_hands: dict[str, int]) -> Figure:
    """Three panels: F1 per track and tIoU on The Way Up and on Kilter, and false hand contacts.

    ``wayup`` and ``kilter`` map a track name (``"<short> — <description>"``; the short part labels panel c)
    to its F1 at the three tIoU thresholds; ``false_hands`` maps
    the same names to false hand contacts on The Way Up (tIoU > 0, pooled).
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1, 1, 0.6]})
        names = list(wayup)
        width = 0.8 / len(names)
        for ax, data, title in ((axes[0], wayup, "(a) The Way Up, held out (LOPO)"),
                                (axes[1], kilter, "(b) Kilter, not retuned")):
            for i, name in enumerate(names):
                xs = [t + (i - (len(names) - 1) / 2) * width for t in range(3)]
                bars = ax.bar(xs, data[name], width, color=SERIES_COLORS[i], edgecolor="white",
                              linewidth=0.6, label=name)
                _bar_labels(ax, bars)
            ax.set_xticks(range(3), TIOU_LABELS)
            ax.set_xlabel("tIoU threshold")
            ax.set_ylim(0.6, 1.0)
            ax.set_title(title)
        axes[0].set_ylabel("F1 (macro over videos)")
        bars = axes[2].bar(range(len(names)), [false_hands[n] for n in names], 0.65, color=SERIES_COLORS[:len(names)],
                           edgecolor="white", linewidth=0.6)
        for b in bars:
            axes[2].annotate(f"{b.get_height():.0f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                             xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom", fontsize=7)
        axes[2].set_xticks(range(len(names)), [n.split(" — ")[0] for n in names])
        axes[2].set_xlabel("track")
        axes[2].set_ylabel("false hand contacts")
        axes[2].set_ylim(0, max(false_hands.values()) * 1.18)
        axes[2].set_title("(c) False hand contacts,\nThe Way Up")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.legend(handles, labels, loc="upper center", ncol=len(names), bbox_to_anchor=(0.5, 1.0))
        return fig


def plot_depth_anchor(offsets: Sequence[float], offset_f1: Sequence[float], wham_f1: float,
                      flat_f1: float, chosen: float) -> Figure:
    """Frame-level F1 of Track 3's nearest-hold distance against the assumed pelvis-to-wall offset.

    Reference lines: WHAM's own depth (``wham_f1``) and the no-depth 2.5D variant (``flat_f1``).
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.6, 2.5))
        ax.plot(offsets, offset_f1, color=TRACK_COLORS["Track 3"], linewidth=1.6, marker="o", markersize=4.5,
                label="anchored 3D body")
        ax.axhline(flat_f1, color="0.35", linewidth=1.0, linestyle="--", label="2.5D (no depth)")
        ax.axhline(wham_f1, color="0.35", linewidth=1.0, linestyle=":", label="WHAM's own depth")
        best = offset_f1[list(offsets).index(chosen)]
        ax.annotate(f"chosen in every fold: {chosen:.2f} m, F1 {best:.2f}", (chosen, best),
                    xytext=(0, -24), textcoords="offset points", ha="center", fontsize=7.5,
                    arrowprops={"arrowstyle": "-", "linewidth": 0.5})
        ax.set_xlabel("assumed pelvis offset in front of the wall (m)")
        ax.set_ylabel("frame-level F1, held out")
        ax.set_xticks(list(offsets))
        ax.set_ylim(0, 1.0)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.25))
        fig.tight_layout()
        return fig


def plot_ablation(variants: Sequence[str], deltas: dict[str, dict[str, Sequence[float]]],
                  colors: Sequence[str] | None = None) -> Figure:
    """Change in F1 when a feature group is removed, per model, at tIoU > 0 and >= 0.5.

    ``deltas[model][metric]`` holds one value per variant, in the order of ``variants``. Models are drawn
    in ``colors`` (default: Track 2 v1 / v2 blue, then Track 2 v3 blue).
    """
    colors = colors or (TRACK_COLORS["Track 2"], TRACK2_V3_COLOR)
    with plt.rc_context(STYLE):
        metrics = list(next(iter(deltas.values())))
        fig, axes = plt.subplots(1, len(metrics), figsize=(7.2, 2.5), sharey=True)
        models = list(deltas)
        height = 0.8 / len(models)
        for ax, metric in zip(axes, metrics):
            for i, model in enumerate(models):
                ys = [v + (i - (len(models) - 1) / 2) * height for v in range(len(variants))]
                ax.barh(ys, deltas[model][metric], height, color=colors[i], edgecolor="white",
                        linewidth=0.6, label=model)
                for y, d in zip(ys, deltas[model][metric]):
                    ax.annotate(f"{d:+.3f}", (d, y), xytext=(3 if d >= 0 else -3, 0), textcoords="offset points",
                                ha="left" if d >= 0 else "right", va="center", fontsize=6.5)
            ax.axvline(0, color="black", linewidth=0.6)
            ax.grid(axis="x", color="0.85", linewidth=0.5)
            ax.grid(axis="y", visible=False)
            ax.set_xlim(-0.14, 0.035)
            ax.set_xlabel(f"Δ F1 vs all cues, tIoU {metric}")
            ax.set_yticks(range(len(variants)), variants)
        axes[0].invert_yaxis()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.legend(handles, labels, loc="upper center", ncol=len(models), bbox_to_anchor=(0.5, 1.0))
        return fig


def plot_min_duration_sweep(curves: dict[str, Sequence[tuple[float, float, float, float]]],
                            chosen: float = 2.0) -> Figure:
    """Precision, recall and F1 at tIoU > 0 against the minimum contact duration, one panel per track.

    ``curves`` maps a panel title to rows ``(min duration s, precision, recall, F1)``. Black and gray lines
    told apart by style and marker, so they are not mistaken for the track colours; ``chosen`` is marked.
    """
    styles = (("precision", "0.45", "--", "s"), ("recall", "0.45", ":", "^"), ("F1", "black", "-", "o"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(curves), figsize=(7.2, 2.6), sharey=True)
        for ax, (name, rows) in zip(axes, curves.items()):
            x = [r[0] for r in rows]
            ax.axvline(chosen, color="0.75", linewidth=0.8, zorder=0)
            for i, (label, color, line, marker) in enumerate(styles, start=1):
                ax.plot(x, [r[i] for r in rows], color=color, linestyle=line, marker=marker, markersize=4,
                        linewidth=1.6 if label == "F1" else 1.0, label=label)
            ax.set_title(name)
            ax.set_xlabel("minimum contact duration (s)")
            ax.set_xticks(x)
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("macro score, tIoU > 0 (LOPO)")
        axes[0].annotate(f"tuned: {chosen:g} s", (chosen, 0.99), xycoords=("data", "axes fraction"),
                         xytext=(3, 0), textcoords="offset points", ha="left", va="top", fontsize=7.5,
                         color="0.3")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
        return fig


def _tint(color: str, amount: float = TINT) -> tuple[float, float, float]:
    """``color`` blended towards white by ``amount`` (0 = unchanged, 1 = white)."""
    return tuple(c + (1 - c) * amount for c in to_rgb(color))


def _box(ax, x: float, y: float, w: float, h: float, text: str, fill: str | tuple = "white",
         bold: bool = False) -> None:
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                facecolor=fill, edgecolor="black", linewidth=0.7))
    ax.text(x, y, text, ha="center", va="center", fontsize=7.4, fontweight="bold" if bold else "normal",
            linespacing=1.25)


def _arrow(ax, a: tuple[float, float], b: tuple[float, float]) -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, linewidth=0.7, color="black",
                                 shrinkA=0, shrinkB=0, zorder=3))


def plot_pipeline() -> Figure:
    """Block diagram of the system: shared inputs and pose, the three tracks, events and evaluation."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(0, 1)
        ax.axis("off")
        rows, h = (0.82, 0.5, 0.18), 0.22
        _box(ax, 0.07, 0.5, 0.13, 0.34, "Monocular video\n+ hold boxes\n+ wall corners", fill="0.92")
        _box(ax, 0.235, 0.5, 0.14, 0.34, "Person detector\n+ 2D pose\n(RTMW-x,\nViTPose++)")
        tracks = ("Track 1: 2D rule\nfingertip / toe to\nhold box (px)",
                  "Track 2: learned\nper-candidate features:\n2D, stillness, context, 3D",
                  "Track 3: 3D rule\nWHAM body + wall pose\n+ depth anchoring")
        decoders = ("near a hold for\n≥ minimum duration", "SVM / boosted trees\n+ temporal decoding",
                    "same rule on 3D\ndistance (m)")
        for y, t, d, name in zip(rows, tracks, decoders, ("Track 1", "Track 2", "Track 3")):
            _box(ax, 0.43, y, 0.19, h, t, fill=_tint(TRACK_COLORS[name]))
            _box(ax, 0.64, y, 0.17, h, d, fill=_tint(TRACK_COLORS[name]))
            _arrow(ax, (0.305, 0.5), (0.335, y))
            _arrow(ax, (0.525, y), (0.555, y))
            _arrow(ax, (0.725, y), (0.785, 0.5 + (y - 0.5) * 0.4))
        _box(ax, 0.865, 0.5, 0.16, 0.30, "Contact events\n(video, limb, hold,\nstart, end, score)", fill="0.92")
        _box(ax, 0.865, 0.88, 0.16, 0.18, "Evaluation (LOPO,\ntIoU matching, P/R/F1)")
        _box(ax, 0.865, 0.12, 0.16, 0.16, "Timeline and\noverlay video")
        _arrow(ax, (0.07 + 0.065, 0.5), (0.235 - 0.07, 0.5))
        _arrow(ax, (0.865, 0.65), (0.865, 0.79))
        _arrow(ax, (0.865, 0.35), (0.865, 0.20))
        # Track 3's 3D distances are also Track 2's 3D feature group (v2, v3).
        ax.add_patch(FancyArrowPatch((0.47, rows[2] + h / 2), (0.47, rows[1] - h / 2), arrowstyle="-|>",
                                     mutation_scale=7, linewidth=0.7, linestyle=(0, (3, 2)), color="black"))
        ax.text(0.48, (rows[1] + rows[2]) / 2, "3D distances", ha="left", va="center", fontsize=6.8,
                style="italic")
        fig.tight_layout(pad=0.1)
        return fig
