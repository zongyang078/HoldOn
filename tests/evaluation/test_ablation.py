"""Tests for the Track 2 ablation helpers (variants, summary numbers, table)."""

from __future__ import annotations

import pytest

from holdon.data.wayup import LabeledEvent
from holdon.evaluation.ablation import ablation_table, summarize, variants
from holdon.events import ContactEvent

TH = [0.0, 0.3, 0.5]


def test_variants_remove_one_group_at_a_time():
    cfg = {"features": {"overlap2d": True, "stillness": True, "context": True, "distance3d": True}, "run_name": "v2"}
    out = variants(cfg)
    names = [s for s, _, _ in out]
    assert names == ["full", "no-overlap2d", "no-stillness", "no-context", "no-distance3d", "only-distance3d"]
    for suffix, _, c in out[1:5]:
        removed = suffix.removeprefix("no-")
        assert c["features"][removed] is False
        assert sum(c["features"].values()) == 3
    assert out[-1][2]["features"] == {"overlap2d": False, "stillness": False, "context": True, "distance3d": True}
    assert cfg["features"]["overlap2d"] is True  # the input config is not changed


def test_variants_skip_groups_that_are_off():
    cfg = {"features": {"overlap2d": True, "stillness": True, "context": False, "distance3d": False}}
    assert [s for s, _, _ in variants(cfg)] == ["full", "no-overlap2d", "no-stillness"]
    with pytest.raises(ValueError):
        variants({"features": {"overlap2d": False}})
    assert [s for s, _, _ in variants({"features": {"overlap2d": True}})] == ["full"]


def test_summarize_and_table():
    v = "p1_green"
    labeled = {v: [LabeledEvent(ContactEvent(v, "left_hand", "1", 0, 99), ((0, 49),)),
                   LabeledEvent(ContactEvent(v, "left_foot", "2", 0, 99))]}
    perfect = {v: [ContactEvent(v, "left_hand", "1", 0, 99), ContactEvent(v, "left_foot", "2", 0, 99)]}
    noisy = {v: [*perfect[v], ContactEvent(v, "right_hand", "3", 0, 50)]}
    a, b = summarize(perfect, labeled, TH), summarize(noisy, labeled, TH)
    assert a.f1 == {0.0: 1.0, 0.3: 1.0, 0.5: 1.0} and a.false_hand == 0
    assert (a.correct_hand, a.total_hand, a.occluded_hand_recall) == (1, 1, 1.0)
    assert b.false_hand == 1 and b.precision_hands == 0.5 and b.f1_feet == 1.0
    lines = ablation_table([("all cues", a), ("noisy", b)], TH)
    assert lines[0].startswith("| Variant | F1 @>0")
    assert "| all cues | 1.000 | 1.000 | 1.000 | — |" in lines[2]
    assert f"| {b.f1[0.0] - 1.0:+.3f} |" in lines[3]
