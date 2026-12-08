"""Tests for the failure analysis (hand-written events, no video)."""

from __future__ import annotations

from holdon.data.wayup import LabeledEvent
from holdon.evaluation.failures import (
    all_failures, failure_counts, gallery_cases, occluded_fraction, video_failures,
)
from holdon.events import ContactEvent

V = "p1_green"
FPS = 25.0


def ev(limb: str, hold: str, a: int, b: int, score: float = 1.0) -> ContactEvent:
    return ContactEvent(V, limb, hold, a, b, score)


def gt(limb: str, hold: str, a: int, b: int, occluded=()) -> LabeledEvent:
    return LabeledEvent(ev(limb, hold, a, b), tuple(occluded))


def kinds(failures):
    return sorted((f.error, f.kind, f.event.limb, f.event.hold_id) for f in failures)


def test_occluded_fraction():
    assert occluded_fraction(gt("left_hand", "1", 0, 9, [(0, 4)])) == 0.5
    assert occluded_fraction(gt("left_hand", "1", 10, 19, [(0, 12), (18, 40)])) == 0.5
    assert occluded_fraction(gt("left_hand", "1", 0, 9)) == 0.0


def test_every_kind_of_error():
    labeled = [
        gt("left_hand", "1", 0, 99),          # matched
        gt("right_hand", "2", 0, 99),         # predicted on hold 3 instead -> FP wrong_hold + FN wrong_hold
        gt("left_foot", "4", 0, 99),          # nothing predicted -> FN missed
        gt("right_foot", "5", 0, 10),         # 0.44 s -> FN short
        gt("right_foot", "w", 200, 300),      # wall push
        gt("left_hand", "6", 200, 260),       # one prediction covers two labels on hold 6 ...
        gt("left_hand", "6", 280, 340),       # ... -> FN merged
    ]
    pred = [
        ev("left_hand", "1", 5, 95),
        ev("left_hand", "1", 96, 99, 0.1),    # second piece of the matched contact -> FP split
        ev("right_hand", "3", 10, 90),
        ev("left_foot", "7", 400, 450),       # no label of the limb then -> FP extra
        ev("left_hand", "6", 200, 340),
    ]
    got = kinds(video_failures(pred, labeled, FPS))
    assert got == sorted([
        ("fp", "split", "left_hand", "1"),
        ("fp", "wrong_hold", "right_hand", "3"),
        ("fp", "extra", "left_foot", "7"),
        ("fn", "wrong_hold", "right_hand", "2"),
        ("fn", "missed", "left_foot", "4"),
        ("fn", "short", "right_foot", "5"),
        ("fn", "wall_push", "right_foot", "w"),
        ("fn", "merged", "left_hand", "6"),
    ])
    wrong = next(f for f in video_failures(pred, labeled, FPS) if f.error == "fp" and f.kind == "wrong_hold")
    assert wrong.other.hold_id == "2"


def test_counts_and_gallery_order():
    labeled = {V: [gt("left_hand", "1", 0, 49), gt("left_foot", "2", 0, 199), gt("right_hand", "3", 0, 99)]}
    failures = all_failures({}, labeled, FPS)
    assert failure_counts(failures) == {("fn", "missed", "hands"): 2, ("fn", "missed", "feet"): 1}
    cases = gallery_cases(failures, {("fn", "missed"): 2})
    # hands first, longest first; the long foot contact is not shown
    assert [(c.event.limb, c.num_frames) for c in cases] == [("right_hand", 100), ("left_hand", 50)]


def test_stricter_threshold_turns_matches_into_errors():
    labeled = [gt("left_hand", "1", 0, 99)]
    pred = [ev("left_hand", "1", 80, 120)]  # tIoU 20 / 121
    assert video_failures(pred, labeled, FPS, threshold=0.0) == []
    got = kinds(video_failures(pred, labeled, FPS, threshold=0.5))
    assert got == [("fn", "merged", "left_hand", "1"), ("fp", "split", "left_hand", "1")]


def test_labelled_closer_in_3d():
    import numpy as np
    import pytest

    from holdon.data.external import Distance3D
    from holdon.evaluation.failures import labelled_closer_in_3d

    labeled = [gt("right_hand", "2", 0, 49)]
    pred = [ev("right_hand", "3", 0, 49)]
    dist = np.full((50, 4, 3), 1.0, np.float32)  # holds "1", "2", "3"
    dist[:, 1, 1] = 0.02                          # right hand 2 cm from the labelled hold 2 ...
    dist[:, 1, 2] = 0.05                          # ... and 5 cm from the predicted hold 3
    dist[40:, 1, 1] = 0.09                        # except in the last ten frames
    d = Distance3D(V, "3d", ("1", "2", "3"), dist)
    fp, fn = sorted(video_failures(pred, labeled, FPS), key=lambda f: f.error, reverse=True)
    assert labelled_closer_in_3d(fp, d) == pytest.approx(0.8) and labelled_closer_in_3d(fn, d) == pytest.approx(0.8)
    missed = video_failures([], labeled, FPS)[0]
    with pytest.raises(ValueError):
        labelled_closer_in_3d(missed, d)
