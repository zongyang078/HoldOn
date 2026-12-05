"""Contact timeline plots (predicted vs ground truth) with matplotlib.

``plot_timeline``: one prediction set; ``plot_tracks_timeline``: every track against the labels;
``render_timeline``: a timeline as an image with its time axis, for the moving cursor of the demo video.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import matplotlib
import numpy as np

matplotlib.use("Agg")  # file output only; works without a display
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from holdon.events import LIMBS, ContactEvent  # noqa: E402

GT_COLOR = "#f0a020"
PRED_COLOR = "#c020c0"


def plot_timeline(
    gt: Sequence[ContactEvent],
    pred: Sequence[ContactEvent],
    fps: float,
    title: str = "",
    limbs: Sequence[str] = LIMBS,
) -> Figure:
    """One row per limb: ground-truth events above, predictions below, hold id written on each bar.

    Time axis in seconds. Returns the figure; the caller saves it.
    """
    fig, ax = plt.subplots(figsize=(12, 0.9 * len(limbs) + 1))
    for row, limb in enumerate(limbs):
        y = len(limbs) - 1 - row
        for events, offset, color in ((gt, 0.18, GT_COLOR), (pred, -0.18, PRED_COLOR)):
            for e in events:
                if e.limb != limb:
                    continue
                start, width = e.start_frame / fps, e.num_frames / fps
                ax.barh(y + offset, width, left=start, height=0.32, color=color, edgecolor="black", linewidth=0.3)
                if width > 1.2:
                    ax.text(start + width / 2, y + offset, e.hold_id, ha="center", va="center", fontsize=7)
    ax.set_yticks(range(len(limbs)), [limb.replace("_", " ") for limb in reversed(limbs)])
    ax.set_xlabel("time (s)")
    ax.set_title(title)
    handles = [Patch(color=GT_COLOR, label="ground truth"), Patch(color=PRED_COLOR, label="prediction")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncols=2, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


TRACK_COLORS: dict[str, str] = {  # one colour per track, used by the timeline and the overlay video
    "Track 1": "#c020c0",  # magenta
    "Track 2": "#2080e0",  # blue
    "Track 3": "#20a040",  # green
}


def plot_tracks_timeline(
    gt: Sequence[ContactEvent],
    preds: Mapping[str, Sequence[ContactEvent]],
    fps: float,
    title: str = "",
    limbs: Sequence[str] = LIMBS,
    window_s: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
    legend: bool = True,
) -> Figure:
    """Ground truth and every track's predictions, one band per limb.

    Each limb band has the ground truth on top and one row per track below it (``preds`` keys, colours
    from ``TRACK_COLORS`` by name prefix). A prediction bar is outlined in red when no ground-truth event
    of that limb on the same hold overlaps it (a false contact). The hold id is written on wide bars.

    Args:
        window_s: optional ``(start, end)`` in seconds to zoom the time axis.
        legend: draw the colour legend under the plot.
    """
    names = list(preds)
    rows = 1 + len(names)
    height = 0.32 * rows * len(limbs) + 1.2
    fig, ax = plt.subplots(figsize=figsize or (12, height))
    yticks, ylabels = [], []
    for b, limb in enumerate(limbs):
        base = (len(limbs) - 1 - b) * (rows + 1)
        series = [("labelled", gt, GT_COLOR)] + [(n, preds[n], track_color(n)) for n in names]
        for r, (name, events, color) in enumerate(series):
            y = base + rows - 1 - r
            yticks.append(y)
            ylabels.append(f"{limb.replace('_', ' ')}: {name}" if r == 0 else name)
            for e in events:
                if e.limb != limb:
                    continue
                start, width = e.start_frame / fps, e.num_frames / fps
                false = r > 0 and not any(g.limb == limb and g.hold_id == e.hold_id and g.start_frame <= e.end_frame
                                          and e.start_frame <= g.end_frame for g in gt)
                ax.barh(y, width, left=start, height=0.8, color=color,
                        edgecolor="red" if false else "black", linewidth=1.6 if false else 0.3)
                if width > 1.0:
                    ax.text(start + width / 2, y, e.hold_id, ha="center", va="center", fontsize=6, color="white")
        if b < len(limbs) - 1:
            ax.axhline(base - 1, color="grey", linewidth=0.5)
    ax.set_yticks(yticks, ylabels, fontsize=7)
    ax.set_ylim(-1, len(limbs) * (rows + 1) - 1)
    if window_s is not None:
        ax.set_xlim(*window_s)
    ax.set_xlabel("time (s)")
    ax.set_title(title)
    handles = [Patch(color=GT_COLOR, label="labelled")] + [Patch(color=track_color(n), label=n) for n in names]
    handles.append(Patch(facecolor="white", edgecolor="red", linewidth=1.6, label="no labelled contact on that hold"))
    ax.grid(axis="x", alpha=0.3)
    if legend:
        fig.legend(handles=handles, loc="lower center", fontsize=8, ncols=len(handles), frameon=False)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    else:
        fig.tight_layout()
    return fig


def track_color(name: str) -> str:
    """Colour of a track by name prefix (``Track 2 - ...`` -> blue)."""
    return next((c for prefix, c in TRACK_COLORS.items() if name.startswith(prefix)), PRED_COLOR)


@dataclass
class TimelineImage:
    """A rendered timeline (BGR image) and the pixel column of a time, for a moving cursor."""

    image: np.ndarray
    x0: float  # pixel column of t0
    x1: float  # pixel column of t1
    t0: float
    t1: float
    y_top: int  # rows of the plot area
    y_bottom: int

    def column(self, t: float) -> int:
        """Pixel column of time ``t`` (seconds)."""
        return int(round(self.x0 + (t - self.t0) / (self.t1 - self.t0) * (self.x1 - self.x0)))


def render_timeline(fig: Figure, width: int) -> TimelineImage:
    """Rasterise a timeline figure to ``width`` pixels (BGR) and keep its time-to-pixel mapping."""
    fig.set_dpi(width / fig.get_size_inches()[0])
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    image = np.ascontiguousarray(rgba[:, :, 2::-1])
    ax = fig.axes[0]
    (t0, t1), bbox = ax.get_xlim(), ax.get_window_extent()
    h = image.shape[0]
    out = TimelineImage(image, bbox.x0, bbox.x1, t0, t1, int(h - bbox.y1), int(h - bbox.y0))
    plt.close(fig)
    return out
