"""Tests for the Kilter contact-label store (pure logic, no video)."""

from __future__ import annotations

from pathlib import Path

import pytest

from holdon.data import wayup
from holdon.data.kilter_labels import LabelStore


def test_start_end_occlusion_and_roundtrip(tmp_path: Path) -> None:
    s = LabelStore()
    s.start("rh", "3", 10)
    s.toggle_occlusion("rh", 12)
    s.toggle_occlusion("rh", 15)
    s.toggle_occlusion("rh", 18)          # left open: closed with the event
    s.start("lf", "w", 11)
    s.end("rh", 20)
    s.end("lf", 30)
    assert s.problems() == []
    assert [e.label for e in s.active_at(20)] == ["rh 3", "lf w"]

    path = tmp_path / "k01_holdUsage.csv"
    assert s.save(path, "k01") == 2
    assert path.read_text().splitlines()[1] == 'rh 3,10,20,"12-15, 18-20"'
    back = LabelStore.load(path)
    assert [(e.label, e.start, e.end, e.occluded) for e in back.sorted_events()] == [
        ("rh 3", 10, 20, [(12, 15), (18, 20)]), ("lf w", 11, 30, [])]

    loaded = wayup.load_hold_usage(path, "k01")  # the evaluation side reads it unchanged
    assert [(e.event.limb, e.event.hold_id, e.occluded) for e in loaded] == [
        ("right_hand", "3", ((12, 15), (18, 20))), ("left_foot", "w", ())]


def test_start_closes_previous_open_event_and_undo() -> None:
    s = LabelStore()
    s.start("lh", "1", 0)
    s.start("lh", "2", 40)                # moved straight to hold 2
    assert [(e.hold, e.start, e.end) for e in s.sorted_events()] == [("1", 0, 39), ("2", 40, None)]
    s.start("lh", "5", 40)                # same frame: replaces the just-opened event
    assert [(e.hold, e.end) for e in s.sorted_events()] == [("1", 39), ("5", None)]
    assert s.undo() and s.undo()
    assert [(e.hold, e.end) for e in s.events] == [("1", None)]
    assert "still open" in s.problems()[0]


def test_edits_and_errors() -> None:
    s = LabelStore()
    e = s.start("rf", "0", 5)
    with pytest.raises(ValueError):
        s.end("rf", 4)
    with pytest.raises(ValueError):
        s.end("lf", 9)
    s.end("rf", 50)
    s.set_start(e, 8)
    s.set_end(e, 30)
    assert (e.start, e.end) == (8, 30)
    other = s.start("rf", "1", 25)
    s.end("rf", 40)
    assert "overlaps" in s.problems()[0]
    s.delete(other)
    assert s.problems() == []


def test_occlusion_on_closed_event() -> None:
    s = LabelStore()
    e = s.start("rf", "0", 0)
    s.end("rf", 100)
    with pytest.raises(ValueError):
        s.toggle_occlusion("rf", 50)           # no open event and none selected
    with pytest.raises(ValueError):
        s.toggle_occlusion("rf", 120, e)       # outside the event
    s.toggle_occlusion("rf", 0, e)
    assert "not ended" in s.problems()[0]
    s.toggle_occlusion("rf", 57, e)
    assert e.occluded == [(0, 57)] and s.problems() == []
    s.clear_occlusion(e)
    assert e.occluded == []


def test_same_hold_is_one_contact() -> None:
    s = LabelStore()
    s.start("rf", "6", 502)
    with pytest.raises(ValueError):
        s.start("rf", "6", 515)               # still on hold 6: no split
    s.end("rf", 590)
    s.start("rf", "6", 591)                   # re-placed right after letting go: flagged
    s.end("rf", 600)
    assert "touch" in s.problems()[0]
