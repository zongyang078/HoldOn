"""Failure analysis: sort a track's errors into kinds for the failure-case gallery.

Matching is the evaluation's own (``holdon.evaluation.matching``, same limb and hold, greedy by score) at
one tIoU threshold. Every unmatched prediction (false positive) and every unmatched ground-truth event
(false negative) gets one kind:

- ``wrong_hold`` (FP): a labelled contact of the same limb overlaps it in time, on another hold;
- ``split`` (FP): it overlaps a labelled contact of the same limb and hold that another prediction already
  matched (one contact reported as several pieces);
- ``extra`` (FP): no labelled contact of the limb overlaps it (e.g. a hand resting in front of a hold);
- ``wall_push`` (FN): a ``w`` event, which no track predicts;
- ``short`` (FN): shorter than ``short_s`` seconds (below the minimum durations the tracks tune);
- ``merged`` (FN): a prediction of the same limb and hold overlaps it but was matched to another labelled
  contact (two contacts reported as one);
- ``wrong_hold`` (FN): a prediction of the same limb overlaps it, on another hold;
- ``missed`` (FN): nothing of the limb overlaps it.

``occluded`` is the fraction of a ground-truth event's frames inside its ``framesOccluded`` ranges.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from holdon.data.external import Distance3D
from holdon.data.wayup import WALL_HOLD_ID, LabeledEvent
from holdon.evaluation.matching import match_events
from holdon.evaluation.metrics import HANDS
from holdon.events import LIMBS, ContactEvent

FP_KINDS = ("extra", "wrong_hold", "split")
FN_KINDS = ("missed", "wrong_hold", "merged", "short", "wall_push")


@dataclass(frozen=True)
class Failure:
    """One error of a track: ``error`` is ``"fp"`` or ``"fn"``; ``other`` is the overlapping event, if any."""

    error: str
    kind: str
    event: ContactEvent
    other: ContactEvent | None = None
    occluded: float = 0.0

    @property
    def is_hand(self) -> bool:
        return self.event.limb in HANDS

    @property
    def num_frames(self) -> int:
        return self.event.end_frame - self.event.start_frame + 1


def _overlaps(a: ContactEvent, b: ContactEvent) -> bool:
    return a.start_frame <= b.end_frame and b.start_frame <= a.end_frame


def occluded_fraction(le: LabeledEvent) -> float:
    """Fraction of the event's frames inside its occluded ranges."""
    e = le.event
    n = e.end_frame - e.start_frame + 1
    hidden = sum(max(0, min(b, e.end_frame) - max(a, e.start_frame) + 1) for a, b in le.occluded)
    return min(hidden, n) / n if n > 0 else 0.0


def video_failures(
    pred: Sequence[ContactEvent], labeled: Sequence[LabeledEvent], fps: float, threshold: float = 0.0,
    short_s: float = 1.0,
) -> list[Failure]:
    """Every false positive and false negative of one video, with its kind."""
    gt = [le.event for le in labeled]
    pairs = match_events(list(pred), gt, threshold)
    matched_p = {i for i, _, _ in pairs}
    matched_g = {j for _, j, _ in pairs}
    out: list[Failure] = []
    for i, p in enumerate(pred):
        if i in matched_p:
            continue
        same_limb = [g for g in gt if g.limb == p.limb and g.hold_id != WALL_HOLD_ID and _overlaps(g, p)]
        same_hold = [g for g in same_limb if g.hold_id == p.hold_id]
        if same_hold:
            out.append(Failure("fp", "split", p, same_hold[0]))
        elif same_limb:
            out.append(Failure("fp", "wrong_hold", p, max(same_limb, key=lambda g: _overlap_len(g, p))))
        else:
            out.append(Failure("fp", "extra", p))
    for j, le in enumerate(labeled):
        if j in matched_g:
            continue
        g = le.event
        occ = occluded_fraction(le)
        others = [p for p in pred if p.limb == g.limb and _overlaps(p, g)]
        if g.hold_id == WALL_HOLD_ID:
            out.append(Failure("fn", "wall_push", g, None, occ))
        elif (g.end_frame - g.start_frame + 1) / fps < short_s:
            out.append(Failure("fn", "short", g, None, occ))
        elif any(p.hold_id == g.hold_id for p in others):
            out.append(Failure("fn", "merged", g, next(p for p in others if p.hold_id == g.hold_id), occ))
        elif others:
            out.append(Failure("fn", "wrong_hold", g, max(others, key=lambda p: _overlap_len(g, p)), occ))
        else:
            out.append(Failure("fn", "missed", g, None, occ))
    return out


def _overlap_len(a: ContactEvent, b: ContactEvent) -> int:
    return max(0, min(a.end_frame, b.end_frame) - max(a.start_frame, b.start_frame) + 1)


def all_failures(
    pred_by_video: Mapping[str, Sequence[ContactEvent]], labeled_by_video: Mapping[str, Sequence[LabeledEvent]],
    fps: float, threshold: float = 0.0, short_s: float = 1.0,
) -> list[Failure]:
    """``video_failures`` of every video of ``labeled_by_video``."""
    return [f for v, labeled in labeled_by_video.items()
            for f in video_failures(list(pred_by_video.get(v, [])), labeled, fps, threshold, short_s)]


def failure_counts(failures: Sequence[Failure]) -> dict[tuple[str, str, str], int]:
    """``(error, kind, "hands" | "feet")`` -> count."""
    return dict(Counter((f.error, f.kind, "hands" if f.is_hand else "feet") for f in failures))


def gallery_cases(failures: Sequence[Failure], per_kind: Mapping[tuple[str, str], int]) -> list[Failure]:
    """The longest failures of each requested ``(error, kind)``, hands first, at most ``n`` per kind.

    Long errors are the clearest to show and cost the most frames; ties break by video and start frame so
    the choice is deterministic.
    """
    out: list[Failure] = []
    for (error, kind), n in per_kind.items():
        pool = [f for f in failures if f.error == error and f.kind == kind]
        pool.sort(key=lambda f: (not f.is_hand, -f.num_frames, f.event.video_id, f.event.start_frame))
        out += pool[:n]
    return out


def labelled_closer_in_3d(f: Failure, dist: Distance3D) -> float:
    """For a ``wrong_hold`` error: fraction of the overlapping frames in which the 3D distance of the limb to
    the labelled hold is smaller than to the predicted one (NaN if no frame has both distances).

    Tells whether Track 3's distances could have picked the right hold where the track did not.
    """
    if f.kind != "wrong_hold" or f.other is None:
        raise ValueError("only wrong_hold errors have a labelled and a predicted hold")
    pred, gt = (f.event, f.other) if f.error == "fp" else (f.other, f.event)
    index = {h: i for i, h in enumerate(dist.hold_ids)}
    if pred.hold_id not in index or gt.hold_id not in index:
        return float("nan")
    a, b = max(pred.start_frame, gt.start_frame), min(pred.end_frame, gt.end_frame)
    li = LIMBS.index(f.event.limb)
    d_pred = dist.dist[a : b + 1, li, index[pred.hold_id]]
    d_gt = dist.dist[a : b + 1, li, index[gt.hold_id]]
    ok = ~np.isnan(d_pred) & ~np.isnan(d_gt)
    return float((d_gt[ok] < d_pred[ok]).mean()) if ok.any() else float("nan")
