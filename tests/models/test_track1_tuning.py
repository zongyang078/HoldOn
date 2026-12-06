"""Tests for the Track 1 LOPO tuning helpers (scoring tests live in tests/evaluation/)."""

from __future__ import annotations

from holdon.data.wayup import participant_of
from holdon.events import ContactEvent
from holdon.models.track1_tuning import expand_grid, lopo_tune


def ev(start, end, hold="1", limb="left_hand", score=1.0, vid="v"):
    return ContactEvent(vid, limb, hold, start, end, score)


def test_expand_grid_dotted_keys():
    configs = expand_grid({"a": 1, "s": {"w": 3}}, {"a": [1, 2], "s.w": [5]})
    assert configs == [{"a": 1, "s": {"w": 5}}, {"a": 2, "s": {"w": 5}}]


def test_lopo_tune_picks_config_on_training_participants_only():
    videos = {"p1_green": "p1", "p2a_green": "p2a", "p2b_green": "p2b"}
    gt = {v: [ev(0, 9, vid=v)] for v in videos}

    def predict(vid, cfg):  # config "good" is right on p1, "bad" is right on p2a/p2b
        right = (cfg["mode"] == "good") == (vid == "p1_green")
        return [ev(0, 9, vid=vid)] if right else [ev(50, 59, vid=vid)]

    result = lopo_tune(videos, predict, gt, [{"mode": "good"}, {"mode": "bad"}], ["mode"],
                       participant_of, [0.5], "mean_f1")
    # holding out p1, training on p2a+p2b prefers "bad", which then fails on p1
    assert result.chosen == {1: {"mode": "bad"}, 2: {"mode": "good"}}
    assert result.test_predictions["p1_green"][0].start_frame == 50


def test_tune_on_all_picks_best_over_every_video():
    from holdon.models.track1_tuning import tune_on_all

    videos = ["a", "b", "c"]
    gt = {v: [ev(0, 9, vid=v)] for v in videos}

    def predict(vid, cfg):  # "x" is right on a only, "y" on b and c
        right = (cfg["mode"] == "x") == (vid == "a")
        return [ev(0, 9, vid=vid)] if right else [ev(50, 59, vid=vid)]

    assert tune_on_all(videos, predict, gt, [{"mode": "x"}, {"mode": "y"}], [0.5], "mean_f1") == 1


def test_median_climber_height_skips_missing_frames_and_videos():
    import numpy as np

    from holdon.models.track1_tuning import median_climber_height

    a = np.array([[0, 0, 10, 100], [0, 0, 10, 300], [np.nan] * 4], dtype=np.float32)  # median 200
    b = np.array([[0, 50, 10, 450]], dtype=np.float32)                                   # 400
    empty = np.full((3, 4), np.nan, dtype=np.float32)
    assert median_climber_height([a, b, empty]) == 300.0


def test_lopo_sweep_tunes_the_other_keys_per_fixed_value():
    from holdon.models.track1_tuning import lopo_sweep

    videos = {"p1_green": "p1", "p3_green": "p3", "p4_green": "p4"}
    gt = {v: [ev(0, 9, vid=v)] for v in videos}
    calls = []

    def predict(vid, cfg):  # only (d=short, s=right) finds the contact
        calls.append((vid, cfg["d"], cfg["s"]))
        ok = cfg["d"] == "short" and cfg["s"] == "right"
        return [ev(0, 9, vid=vid)] if ok else [ev(50, 59, vid=vid)]

    out = lopo_sweep(videos, predict, gt, {"d": None, "s": None}, {"d": ["x"], "s": ["wrong", "right"]}, "d",
                     ["short", "long"], participant_of, [0.5], "mean_f1")
    assert set(out) == {"short", "long"}
    assert all(c == {"s": "right"} for c in out["short"].chosen.values())
    assert out["short"].test_predictions["p1_green"][0].start_frame == 0
    assert out["long"].test_predictions["p1_green"][0].start_frame == 50
    assert len(calls) == len(set(calls))  # every (video, config) predicted once
