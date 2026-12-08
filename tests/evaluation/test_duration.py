"""Tests for recall by labelled contact duration."""

from __future__ import annotations

from holdon.evaluation.duration import recall_by_duration
from holdon.events import ContactEvent


def ev(start, end, hold="1", limb="left_hand", vid="v"):
    return ContactEvent(vid, limb, hold, start, end, 1.0)


def test_recall_by_duration_bins_and_skips_wall_pushes():
    gt = {"v": [ev(0, 9), ev(20, 59, limb="left_foot", hold="2"), ev(100, 109, hold="w"), ev(200, 299, hold="3")]}
    pred = {"v": [ev(0, 9), ev(200, 299, hold="3")]}  # the 40-frame foot contact is missed
    bins = recall_by_duration(pred, gt, fps=10.0, bins_s=(0.0, 2.0, 5.0, float("inf")))
    assert [(b.contacts, b.hands, b.recalled) for b in bins] == [(1, 1, 1), (1, 0, 0), (1, 1, 1)]
    assert [b.label for b in bins] == ["0–2 s", "2–5 s", "≥ 5 s"]
    assert bins[1].recall == 0.0


def test_recall_by_duration_respects_tiou_threshold():
    gt = {"v": [ev(0, 99)]}
    pred = {"v": [ev(90, 99)]}  # tIoU 0.1
    assert sum(b.recalled for b in recall_by_duration(pred, gt, 25.0, threshold=0.0)) == 1
    assert sum(b.recalled for b in recall_by_duration(pred, gt, 25.0, threshold=0.5)) == 0
