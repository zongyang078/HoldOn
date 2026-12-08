"""Track 2 ablation: remove 2D, stillness, context and 3D cues one at a time.

Every variant is the full Track 2 configuration with one feature group of ``holdon.features.build``
switched off; it is trained and tuned under the same LOPO protocol (``holdon.training.pipeline``).
The candidate rows stay the same in every variant (they are chosen by 2D keypoint-to-box distance),
so a variant only changes what the classifier sees, never which (frame, limb, hold) rows exist.
``summarize`` turns one variant's held-out events into the numbers of the ablation table.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from holdon.evaluation.grouped import by_limb_type, occlusion_frame_recall
from holdon.evaluation.metrics import FEET, HANDS, GroundTruth, as_events, video_counts
from holdon.events import ContactEvent

GROUPS = ("overlap2d", "stillness", "context", "distance3d")
LABELS = {
    "overlap2d": "2D overlap",
    "stillness": "stillness",
    "context": "temporal context",
    "distance3d": "3D distance",
}


def variants(cfg: Mapping[str, Any], groups: Sequence[str] = GROUPS) -> list[tuple[str, str, dict[str, Any]]]:
    """``(run_suffix, label, config)`` of the full model and of every leave-one-group-out variant.

    Only groups that are on in ``cfg`` are removed; the full model comes first. With 3D cues on, a last
    variant keeps only them (and their temporal context): the learned counterpart of Track 3's rule.
    """
    on = [g for g in groups if cfg["features"].get(g)]
    if not on:
        raise ValueError("No feature group is enabled in the config")
    out = [("full", "all cues", copy.deepcopy(dict(cfg)))]
    for g in on:
        if len(on) == 1:
            break  # removing the only group leaves nothing to train on
        c = copy.deepcopy(dict(cfg))
        c["features"][g] = False
        out.append((f"no-{g}", f"without {LABELS[g]}", c))
    if cfg["features"].get("distance3d") and len(on) > 1:
        c = copy.deepcopy(dict(cfg))
        for g in on:
            c["features"][g] = g in ("distance3d", "context")
        out.append(("only-distance3d", "3D distance only" + (" (+ context)" if c["features"].get("context") else ""), c))
    return out


@dataclass
class Summary:
    """The ablation-table numbers of one variant (macro over videos; hand counts pooled at tIoU > 0)."""

    f1: dict[float, float]  # threshold -> F1, all limbs
    f1_hands: float  # at the first threshold
    f1_feet: float
    precision_hands: float
    false_hand: int
    correct_hand: int
    total_hand: int
    occluded_hand_recall: float
    occluded_foot_recall: float


def summarize(
    preds: Mapping[str, Sequence[ContactEvent]], labeled: Mapping[str, Sequence[GroundTruth]],
    thresholds: Sequence[float],
) -> Summary:
    """Score one variant's held-out events (``labeled`` keys are the videos averaged)."""
    th = [float(t) for t in thresholds]
    parts = by_limb_type(preds, labeled, th)
    hand = [video_counts(list(preds.get(v, [])), as_events(labeled[v]), th, HANDS)[th[0]] for v in labeled]
    return Summary(
        f1={t: parts["all"][t]["f1"] for t in th},
        f1_hands=parts["hands"][th[0]]["f1"],
        f1_feet=parts["feet"][th[0]]["f1"],
        precision_hands=parts["hands"][th[0]]["precision"],
        false_hand=sum(c.fp for c in hand),
        correct_hand=sum(c.tp for c in hand),
        total_hand=sum(c.tp + c.fn for c in hand),
        occluded_hand_recall=occlusion_frame_recall(preds, labeled, HANDS)["occluded"].recall,
        occluded_foot_recall=occlusion_frame_recall(preds, labeled, FEET)["occluded"].recall,
    )


def ablation_table(rows: Sequence[tuple[str, Summary]], thresholds: Sequence[float]) -> list[str]:
    """Markdown table: one row per variant, change in F1 (tIoU > 0) against the first row."""
    from holdon.evaluation.report import threshold_label

    th = [float(t) for t in thresholds]
    head = ["Variant", *[f"F1 @{threshold_label(t)}" for t in th], f"Δ F1 @{threshold_label(th[0])}",
            "hands F1", "feet F1", "hand precision", "false hand contacts", "correct hand contacts",
            "occluded hand frames", "occluded foot frames"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    base = rows[0][1].f1[th[0]] if rows else 0.0
    for name, s in rows:
        delta = s.f1[th[0]] - base
        cells = [name, *[f"{s.f1[t]:.3f}" for t in th], "—" if name == rows[0][0] else f"{delta:+.3f}",
                 f"{s.f1_hands:.3f}", f"{s.f1_feet:.3f}", f"{s.precision_hands:.3f}", str(s.false_hand),
                 f"{s.correct_hand} of {s.total_hand}", f"{s.occluded_hand_recall:.3f}",
                 f"{s.occluded_foot_recall:.3f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines
