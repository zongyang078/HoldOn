"""Tests for the Markdown evaluation report (synthetic events, no dataset)."""

from __future__ import annotations

from holdon.data.wayup import LabeledEvent
from holdon.evaluation.report import breakdown_report, metrics_table, threshold_label
from holdon.events import ContactEvent

TH = [0.0, 0.3, 0.5]


def labeled(video: str) -> list[LabeledEvent]:
    return [LabeledEvent(ContactEvent(video, "left_hand", "1", 0, 99), ((0, 49),)),
            LabeledEvent(ContactEvent(video, "right_foot", "2", 0, 99)),
            LabeledEvent(ContactEvent(video, "left_foot", "w", 10, 20))]


def test_threshold_label():
    assert [threshold_label(t) for t in TH] == [">0", "≥0.3", "≥0.5"]


def test_metrics_table_shape_and_values():
    m = {t: {"precision": 1.0, "recall": 0.5, "f1": 2 / 3, "mean_tiou": 0.9} for t in TH}
    lines = metrics_table([("all", m)], TH, "Track")
    assert lines[0] == "| Track | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |"
    assert lines[1].count("---") == 5
    assert lines[2] == "| all | " + " | ".join(["1.000 / 0.500 / **0.667**"] * 3) + " | 0.900 |"


def test_breakdown_report_sections_and_counts():
    gt = {v: labeled(v) for v in ("p1_green", "p1_orange", "p2a_green", "p2b_orange")}
    pred = {v: [g.event for g in gt[v][:2]] for v in gt}  # perfect except the wall push
    lines = breakdown_report(pred, gt, TH, title="Test run", experience_groups={1: "≤ 2 years", 2: "> 2 years"})
    text = "\n".join(lines)
    assert lines[0] == "# Test run"
    assert "8 predicted and 12 ground-truth events (4 wall pushes `w`" in text
    for section in ("## All limbs, hands, feet", "## Route", "## Occluded vs visible", "## Climber experience"):
        assert section in text
    assert "| green (2 videos) |" in text and "| orange (2 videos) |" in text
    # hands: 200 occluded frames, all recalled; the wall push is never predicted
    assert "| hands | 200 | 1.000 | 200 | 1.000 |" in text
    assert "≤ 2 years (1 participants, 2 videos)" in text and "> 2 years (1 participants, 2 videos)" in text
    no_exp = breakdown_report(pred, gt, TH, title="x")
    assert not any("Climber experience" in line for line in no_exp)
