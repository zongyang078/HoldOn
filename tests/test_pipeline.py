"""Tests for the integration layer: which videos a track is fitted on, and prediction through it."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from holdon.data.external import Distance3D
from holdon.data.wayup import Hold, LabeledEvent
from holdon.events import ContactEvent
from holdon.pipeline import Pipeline, VideoData, VideoSource

TRACK3 = {"distance_threshold_m": 0.05, "assign": "nearest", "min_duration_s": 0.5, "merge_gap_frames": 2,
          "smoothing_frames": 1, "tuning": {"objective": "mean_f1", "grid": {"distance_threshold_m": [0.05, 0.10]}}}


def _source(vid: str, recording: str | None) -> VideoSource:
    return VideoSource(vid, "wayup" if recording else "kilter", Path(f"{vid}.mp4"), Path("holds.json"), None, recording)


def _data(source: VideoSource, contact_m: float) -> VideoData:
    """100 frames; the left hand is ``contact_m`` from hold 0 in frames 0-49 (labelled), far otherwise."""
    dist = np.ones((100, 4, 1), dtype=np.float32)
    dist[:50, 0, 0] = contact_m
    gt = LabeledEvent(ContactEvent(source.video_id, "left_hand", "0", 0, 49, 1.0))
    return VideoData(source, 100, 25.0, [Hold("0", 0, 0, 10, 10, False)], [gt],
                     dist=Distance3D(source.video_id, "3d", ("0",), dist))


class _Synthetic(Pipeline):
    """Three The Way Up participants and one Kilter clip, all in memory."""

    def __init__(self) -> None:
        super().__init__({}, {"tracks": {3: {"name": "Track 3"}}}, {}, {"tiou_thresholds": [0.0, 0.5]})
        self._track_cfg[3] = TRACK3
        # p1 and p2 touch at 4 cm, p3 at 9 cm: only a 0.10 m threshold finds p3's contact.
        self.wayup = [_source("p1_green", "p1"), _source("p2_green", "p2"), _source("p3_green", "p3")]
        self.kilter = [_source("k01_c1_r1", None)]
        for s, m in zip(self.wayup + self.kilter, (0.04, 0.04, 0.09, 0.09)):
            self._data[s.video_id] = _data(s, m)

    def sources(self, dataset: str) -> list[VideoSource]:
        return self.wayup if dataset == "wayup" else self.kilter


def test_fit_leaves_out_the_videos_participant():
    pipe = _Synthetic()
    p1, _, p3 = pipe.wayup
    # Fitted on p2 + p3: only 0.10 m finds p3's contact.
    assert pipe.model_for(3, p1).config["distance_threshold_m"] == 0.10
    assert pipe.model_for(3, p1).fit_videos == ("p2_green", "p3_green")
    # Fitted on p1 + p2: both thresholds score the same and the first grid value is kept, so p3 is missed.
    assert pipe.model_for(3, p3).config["distance_threshold_m"] == 0.05
    assert pipe.detect(3, p3) == []
    assert [(e.limb, e.hold_id, e.start_frame, e.end_frame) for e in pipe.detect(3, p1)] == [("left_hand", "0", 0, 49)]


def test_kilter_uses_all_wayup_videos():
    pipe = _Synthetic()
    clip = pipe.kilter[0]
    model = pipe.model_for(3, clip)
    assert clip.participant is None
    assert model.fit_videos == ("p1_green", "p2_green", "p3_green")
    assert model.chosen == {"distance_threshold_m": 0.10}
    assert len(pipe.detect_all(3, pipe.kilter)["k01_c1_r1"]) == 1
    assert pipe.labeled(pipe.kilter)["k01_c1_r1"][0].event.hold_id == "0"


def test_wayup_sources_and_nearest_3d(tmp_path):
    from holdon.pipeline import wayup_sources
    from holdon.visualization.demo import nearest_3d

    for rec in ("p2b", "p1", "p2a", "notes"):
        (tmp_path / rec).mkdir()
    sources = wayup_sources({"raw": {"wayup": str(tmp_path)}})
    assert [s.video_id for s in sources] == ["p1_green", "p1_orange", "p2a_green", "p2a_orange",
                                             "p2b_green", "p2b_orange"]
    assert sources[3].participant == 2 and sources[3].holds.name == "orange_routeAnnotation.json"

    d = _data(_source("p1_green", "p1"), 0.04).dist
    assert nearest_3d(d, 10) == {"left_hand": "3D: 4 cm to hold 0", "right_hand": "3D: 100 cm to hold 0",
                                 "left_foot": "3D: 100 cm to hold 0", "right_foot": "3D: 100 cm to hold 0"}


def test_track2_reads_the_distance_file_when_3d_features_are_on(track2_cfg):
    from tests.conftest import make_climb

    pose, holds, labeled = make_climb("p1_green", num_frames=100)
    for use_3d in (False, True):
        pipe = _Synthetic()
        pipe._track_cfg[2] = {**track2_cfg, "features": {**track2_cfg["features"], "distance3d": use_3d}}
        d = pipe._data["p1_green"]
        d.pose, d.holds, d.labeled = pose, holds, labeled
        d.dist = Distance3D("p1_green", "3d", ("1", "0"), np.ones((100, 4, 2), np.float32))
        table = pipe.load(pipe.wayup[0], 2).table
        assert ("d3" in table.names) is use_3d
        if use_3d:
            assert (table.X[:, table.names.index("d3")] == 1).all()
