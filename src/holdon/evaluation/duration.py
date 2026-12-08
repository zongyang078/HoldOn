"""Recall of ground-truth contacts grouped by their duration.

Answers "which contacts does a minimum-duration rule miss?": every labelled contact (wall pushes ``w``
excluded, no track predicts them) falls into one duration bin and counts as recalled if greedy matching
(``holdon.evaluation.matching.match_events``) pairs it with a prediction at the given tIoU threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from holdon.evaluation.matching import match_events
from holdon.evaluation.metrics import HANDS
from holdon.events import ContactEvent

DEFAULT_BINS_S: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0, float("inf"))
WALL = "w"


@dataclass
class DurationBin:
    """Labelled contacts with a duration in ``[low_s, high_s)`` and how many were recalled."""

    low_s: float
    high_s: float
    contacts: int = 0
    hands: int = 0
    recalled: int = 0

    @property
    def recall(self) -> float:
        """Recalled / contacts (0 if the bin is empty)."""
        return self.recalled / self.contacts if self.contacts else 0.0

    @property
    def label(self) -> str:
        """``0.5–1 s``, ``≥ 4 s``."""
        if self.high_s == float("inf"):
            return f"≥ {self.low_s:g} s"
        return f"{self.low_s:g}–{self.high_s:g} s"


def contact_duration_s(event: ContactEvent, fps: float) -> float:
    """Length of an inclusive frame interval in seconds."""
    return (event.end_frame - event.start_frame + 1) / fps


def recall_by_duration(
    pred_by_video: Mapping[str, Sequence[ContactEvent]],
    gt_by_video: Mapping[str, Sequence[ContactEvent]],
    fps: float,
    threshold: float = 0.0,
    bins_s: Sequence[float] = DEFAULT_BINS_S,
) -> list[DurationBin]:
    """Pooled recall of the labelled contacts per duration bin.

    Args:
        pred_by_video: predictions per video id (videos missing here have none).
        gt_by_video: ground-truth events per video id; ``w`` events are skipped.
        fps: frame rate of every video.
        threshold: tIoU threshold of the matching (0.0 = any overlap).
        bins_s: increasing bin edges in seconds; the last may be ``inf``.
    """
    out = [DurationBin(lo, hi) for lo, hi in zip(bins_s[:-1], bins_s[1:])]
    for vid, events in gt_by_video.items():
        gt = [e for e in events if e.hold_id != WALL]
        found = {gi for _, gi, _ in match_events(list(pred_by_video.get(vid, [])), gt, threshold)}
        for i, e in enumerate(gt):
            d = contact_duration_s(e, fps)
            b = next((b for b in out if b.low_s <= d < b.high_s), None)
            if b is None:
                continue
            b.contacts += 1
            b.hands += e.limb in HANDS
            b.recalled += i in found
    return out
