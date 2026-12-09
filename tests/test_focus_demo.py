"""Tests for the focused demo segments (holdon.visualization.focus_demo) on a tiny synthetic video."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from holdon.data.wayup import Hold
from holdon.events import ContactEvent
from holdon.visualization.demo import DemoClip
from holdon.visualization.focus_demo import (
    FRAME_SIZE, DemoStyle, Freeze, Slow, _schedule, focus_segment, holds_at, raw_segment, smooth_crop,
    terminal_segment, wrap, write_frames,
)

FPS = 10.0


def _video(path, n=8, size=(120, 160)):
    """A tiny grey video with a moving white square; ``size`` = (width, height)."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    for i in range(n):
        frame = np.full((h, w, 3), 90, np.uint8)
        cv2.rectangle(frame, (10 + i, 20), (30 + i, 40), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def clip(tmp_path):
    holds = [Hold("1", 10, 20, 30, 40, False), Hold("2", 40, 60, 60, 80, False), Hold("10", 70, 100, 90, 120, True)]
    gt = [ContactEvent("v", "left_hand", "1", 0, 7), ContactEvent("v", "right_foot", "w", 2, 5)]
    preds = {
        "Track 1 - 2D rule": [ContactEvent("v", "left_hand", "2", 0, 7), ContactEvent("v", "left_hand", "10", 3, 6)],
        "Track 2 - trees": [ContactEvent("v", "left_hand", "1", 1, 7)],
    }
    return DemoClip("v", _video(tmp_path / "v.mp4"), FPS, holds, gt, preds)


def test_holds_at_lists_every_overlapping_hold_in_numeric_order(clip):
    at4 = holds_at(clip.preds["Track 1 - 2D rule"], 4)
    assert at4["left_hand"] == ("2", "10") and at4["right_hand"] == ()
    assert holds_at(clip.gt, 3)["right_foot"] == ("w",)


def test_schedule_slows_and_freezes():
    out = list(_schedule(range(0, 4), FPS, [Slow(0.1, 0.2, 0.5)], [Freeze(0.3, "hi", 0.2)]))
    frames = [t for t, _ in out]
    assert frames == [0, 1, 1, 2, 2, 3, 3, 3]          # frames 1 and 2 doubled, 2 freeze frames at 3
    assert [c for _, c in out].count("hi") == 2


def test_wrap_keeps_lines_inside_width():
    font = DemoStyle().get("font", 20)
    lines = wrap("one two three four five six seven eight", font, 120)
    assert len(lines) > 1 and all(font.getlength(line) <= 120 for line in lines)


def test_smooth_crop_has_fixed_size_inside_video(clip):
    crops = smooth_crop(clip, range(0, 8), (120, 160), 0.5, 1.2)
    sizes = {(x2 - x1, y2 - y1) for x1, y1, x2, y2 in crops.values()}
    assert sizes == {(96, 80)}
    assert all(0 <= x1 and x2 <= 120 and 0 <= y1 and y2 <= 160 for x1, y1, x2, y2 in crops.values())


def test_focus_segment_frames(clip):
    frames = list(focus_segment(clip, 0.0, 0.4, DemoStyle(), "Title", "sub", focus="left_hand", crop_height=0.6,
                                hint="watch", slow=[Slow(0.1, 0.1, 0.5)], freezes=[Freeze(0.2, "frozen", 0.2)]))
    assert len(frames) == 5 + 1 + 2
    assert all(f.shape == (FRAME_SIZE[1], FRAME_SIZE[0], 3) for f in frames)
    assert not np.array_equal(frames[0], frames[-1])


def test_raw_segment_handles_a_video_wider_than_the_frame(tmp_path):
    video = _video(tmp_path / "wide.mp4", n=3, size=(400, 100))
    c = DemoClip("w", video, FPS, [], [], {})
    frames = list(raw_segment(c, 0.0, 0.1, DemoStyle(), "input"))
    assert len(frames) == 2 and frames[0].shape == (FRAME_SIZE[1], FRAME_SIZE[0], 3)


def test_terminal_segment_and_write(tmp_path):
    seg = list(terminal_segment(["$ run", "# note", "out"], DemoStyle(), FPS, type_s=0.3, line_s=0.1, hold_s=0.2))
    assert len(seg) == 3 + 2 + 2
    n = write_frames([iter(seg[:3])], tmp_path / "t.mp4", FPS)
    assert n == 3 and (tmp_path / "t.mp4").stat().st_size > 0
