"""System integration: run any track on any video of The Way Up or Kilter through one interface.

Every track is used the same way: **fit** on The Way Up videos, then **predict** a video. Which videos
the fit may use depends on the video (docs/interfaces.md §5 and §6a):

- a The Way Up video is predicted by a model fitted on the other participants (one LOPO fold), so its
  events equal the held-out predictions of the track's own script (``events_lopo.csv``);
- a Kilter clip is predicted by a model fitted on all 22 The Way Up videos (no Kilter data is used).

Tracks (``configs/pipeline.yaml`` names the config each one runs with):

- 1 — 2D rule: grid of ``configs/track1.yaml`` -> ``tuning`` scored on the fit videos, best config applied
  (``holdon.models.rules.track1_events``);
- 2 — SVM on 2D cues: ``holdon.training.train.fit_track2`` / ``predict_track2``;
- 3 — 3D distance rule: grid of ``configs/track3.yaml`` -> ``tuning`` (``holdon.models.rules.track3_events``).

Inputs are the official data versions of ``configs/paths.yaml`` (pose files for Tracks 1 and 2, distance
files for Track 3); WHAM and the pose models run outside this package (external/).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from holdon.config import load_config
from holdon.data import kilter, wayup
from holdon.data.external import Distance3D, Pose2D, load_distance3d, load_pose2d, pose2d_path
from holdon.data.video import video_info
from holdon.data.wayup import Hold, LabeledEvent
from holdon.evaluation.metrics import macro_metrics, objective_value, video_counts
from holdon.events import ContactEvent
from holdon.features.build import FeatureTable, build_video_table
from holdon.models.rules import track1_events
from holdon.models.track1_tuning import expand_grid, get_dotted
from holdon.models.track3 import make_predictor
from holdon.training.train import Track2Model, fit_track2, predict_track2

logger = logging.getLogger(__name__)

TRACKS: tuple[int, ...] = (1, 2, 3)
DATASETS: tuple[str, ...] = ("wayup", "kilter")


@dataclass(frozen=True)
class VideoSource:
    """Where one video and its annotations live."""

    video_id: str
    dataset: str            # "wayup" | "kilter"
    video: Path
    holds: Path             # route annotation (hold boxes)
    labels: Path | None     # contact labels (holdUsage csv), None if unlabelled
    recording: str | None   # The Way Up recording (``p2b``), None for Kilter

    @property
    def participant(self) -> int | None:
        """The Way Up participant (``p2a`` and ``p2b`` -> 2), None for Kilter."""
        return wayup.participant_of(self.recording) if self.recording else None


def wayup_sources(paths: Mapping[str, Any]) -> list[VideoSource]:
    """The 22 The Way Up videos in recording / route order."""
    root = Path(paths["raw"]["wayup"])
    return [VideoSource(wayup.video_id(rec, route), "wayup", wayup.video_path(root, rec, route),
                        root / rec / f"{route}_routeAnnotation.json", root / rec / f"{route}_holdUsage.csv", rec)
            for rec in wayup.list_recordings(root) for route in wayup.ROUTES]


def kilter_sources(paths: Mapping[str, Any], kilter_cfg: Mapping[str, Any]) -> list[VideoSource]:
    """The labelled Kilter climbs (``holdon.data.kilter.climb_clips``)."""
    return [VideoSource(c.clip_id, "kilter", c.video, c.holds, c.labels, None)
            for c in kilter.climb_clips(paths["raw"]["kilter"], dict(kilter_cfg))]


@dataclass
class VideoData:
    """One video loaded for prediction: what every track needs, loaded on first use."""

    source: VideoSource
    num_frames: int
    fps: float
    holds: list[Hold]
    labeled: list[LabeledEvent]
    pose: Pose2D | None = None
    dist: Distance3D | None = None
    table: FeatureTable | None = None  # Track 2 features

    @property
    def gt(self) -> list[ContactEvent]:
        """Ground-truth events (empty if unlabelled)."""
        return [le.event for le in self.labeled]


@dataclass
class FittedModel:
    """A fitted track: the chosen config (Tracks 1, 3) or SVM + decoding parameters (Track 2)."""

    track: int
    fit_videos: tuple[str, ...]
    config: dict[str, Any] | None = None
    track2: Track2Model | None = None
    chosen: dict[str, Any] = field(default_factory=dict)  # the tuned values, for reports


class Pipeline:
    """Fit tracks on The Way Up and predict videos of either dataset.

    Args:
        paths: ``configs/paths.yaml``.
        pipeline_cfg: ``configs/pipeline.yaml``.
        kilter_cfg: ``configs/kilter.yaml``.
        eval_cfg: ``configs/eval.yaml`` (tIoU thresholds of the tuning objectives).
    """

    def __init__(self, paths: Mapping[str, Any], pipeline_cfg: Mapping[str, Any],
                 kilter_cfg: Mapping[str, Any], eval_cfg: Mapping[str, Any]) -> None:
        self.paths, self.cfg, self.kilter_cfg = paths, pipeline_cfg, kilter_cfg
        self.thresholds = [float(t) for t in eval_cfg["tiou_thresholds"]]
        self._data: dict[str, VideoData] = {}
        self._models: dict[tuple[int, int | None], FittedModel] = {}
        self._counts: dict[tuple[int, int, str], Any] = {}  # (track, config index, video) -> counts
        self._grids: dict[int, list[dict[str, Any]]] = {}  # rule track -> candidate configs
        self._grid_keys: dict[int, list[str]] = {}
        self._t3_predict: dict[str, Any] = {}  # video -> Track 3 predictor (distances pre-smoothed)
        self._track_cfg: dict[int, dict[str, Any]] = {}

    @classmethod
    def from_files(cls, paths: str = "configs/paths.yaml", pipeline: str = "configs/pipeline.yaml",
                   kilter_cfg: str = "configs/kilter.yaml", eval_cfg: str = "configs/eval.yaml") -> "Pipeline":
        """Pipeline from config file paths."""
        return cls(load_config(paths), load_config(pipeline), load_config(kilter_cfg), load_config(eval_cfg))

    # ------------------------------------------------------------------ data

    def sources(self, dataset: str) -> list[VideoSource]:
        """Every video of ``dataset`` (``wayup`` or ``kilter``)."""
        if dataset == "wayup":
            return wayup_sources(self.paths)
        if dataset == "kilter":
            return kilter_sources(self.paths, self.kilter_cfg)
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {DATASETS}")

    def find(self, video_id: str) -> VideoSource:
        """The source of a video id of either dataset (``p3_orange``, ``k07_c2_r3``)."""
        for dataset in DATASETS:
            for s in self.sources(dataset):
                if s.video_id == video_id:
                    return s
        raise KeyError(f"{video_id}: not a The Way Up video or a labelled Kilter climb")

    def track_config(self, track: int) -> dict[str, Any]:
        """The config a track runs with: its config file plus the overrides of ``configs/pipeline.yaml``."""
        if track not in self._track_cfg:
            spec = self.cfg["tracks"][track]
            cfg = load_config(spec["config"])
            cfg.update(copy.deepcopy(spec.get("overrides") or {}))
            self._track_cfg[track] = cfg
        return copy.deepcopy(self._track_cfg[track])

    def _version(self, dataset: str, kind: str) -> str:
        return self.paths["versions"][self.cfg["datasets"][dataset][kind]]

    def load(self, source: VideoSource, track: int) -> VideoData:
        """The video's data with the inputs of ``track`` loaded (cached)."""
        d = self._base(source)
        if track in (1, 2) and d.pose is None:
            folder = Path(self.paths["interim"]["pose2d"]) / self._version(source.dataset, "pose2d")
            d.pose = load_pose2d(pose2d_path(folder, source.video_id))
            _check_frames(source.video_id, "pose file", d.pose.num_frames, d.num_frames)
        needs_dist = track == 3 or (track == 2 and self.track_config(2)["features"].get("distance3d"))
        if needs_dist and d.dist is None:
            folder = Path(self.paths["processed"]["distance3d"]) / self._version(source.dataset, "distance3d")
            d.dist = load_distance3d(folder / f"{source.video_id}.npz")
            _check_frames(source.video_id, "distance file", d.dist.num_frames, d.num_frames)
        if track == 2 and d.table is None:
            d.table = build_video_table(d.pose, d.holds, d.labeled, self.track_config(2), d.dist)
        return d

    # ------------------------------------------------------------------ fitting

    def _rule_grid(self, track: int, fit: Sequence[VideoData]) -> list[dict[str, Any]]:
        """Candidate configs of a rule track (Track 1 adds the ``min_score`` grid of its pose model)."""
        if track not in self._grids:
            cfg = self.track_config(track)
            grid = dict(cfg["tuning"]["grid"])
            if track == 1:
                cfg["pose_version"] = self._version("wayup", "pose2d")
                model = fit[0].pose.model
                prefix = next(p for p in cfg["tuning"]["min_score_grid"] if model.startswith(p))
                grid[f"min_score.{prefix}"] = cfg["tuning"]["min_score_grid"][prefix]
            self._grids[track] = expand_grid(cfg, grid)
            self._grid_keys[track] = list(grid)
        return self._grids[track]

    def _rule_predict(self, track: int, d: VideoData, cfg: Mapping[str, Any]) -> list[ContactEvent]:
        if track == 1:
            return track1_events(d.pose, d.holds, cfg)
        vid = d.source.video_id
        if vid not in self._t3_predict:
            self._t3_predict[vid] = make_predictor({vid: d.dist}, self._grids[3], d.fps)
        return self._t3_predict[vid](vid, cfg)

    def fit(self, track: int, exclude_participant: int | None = None) -> FittedModel:
        """Fit ``track`` on The Way Up without ``exclude_participant`` (None = all 22 videos; cached)."""
        key = (track, exclude_participant)
        if key in self._models:
            return self._models[key]
        fit = [self.load(s, track) for s in self.sources("wayup") if s.participant != exclude_participant]
        if track in (1, 3):
            configs = self._rule_grid(track, fit)
            scores = []
            for c, cfg in enumerate(configs):
                per_video = []
                for d in fit:
                    k = (track, c, d.source.video_id)
                    if k not in self._counts:
                        self._counts[k] = video_counts(self._rule_predict(track, d, cfg), d.gt, self.thresholds)
                    per_video.append(self._counts[k])
                scores.append(objective_value(macro_metrics(per_video), configs[0]["tuning"]["objective"]))
            best = copy.deepcopy(configs[int(np.argmax(scores))])
            model = FittedModel(track, tuple(d.source.video_id for d in fit), config=best,
                                chosen={k: get_dotted(best, k) for k in self._grid_keys[track]})
        elif track == 2:
            cfg = self.track_config(2)
            fps = fit[0].fps
            m = fit_track2({d.source.video_id: d.table for d in fit}, {d.source.video_id: d.labeled for d in fit},
                           {d.source.video_id: d.num_frames for d in fit},
                           {d.source.video_id: d.source.participant for d in fit}, cfg, self.thresholds, fps)
            model = FittedModel(2, tuple(d.source.video_id for d in fit), track2=m, chosen=dict(m.params))
        else:
            raise ValueError(f"unknown track {track}, expected one of {TRACKS}")
        logger.info("track %d fitted on %d videos (without participant %s): %s", track, len(fit),
                    exclude_participant, model.chosen)
        self._models[key] = model
        return model

    # ------------------------------------------------------------------ prediction

    def model_for(self, track: int, source: VideoSource) -> FittedModel:
        """The model that may predict ``source``: without its participant (The Way Up) or on all 22 videos."""
        return self.fit(track, source.participant)

    def detect(self, track: int, source: VideoSource) -> list[ContactEvent]:
        """Contact events of one video by one track (docs/interfaces.md §4)."""
        model = self.model_for(track, source)
        d = self.load(source, track)
        if track == 2:
            preds, _ = predict_track2(model.track2, {source.video_id: d.table}, {source.video_id: d.num_frames},
                                      d.fps)
            return preds[source.video_id]
        return self._rule_predict(track, d, model.config)

    def detect_all(self, track: int, sources: Sequence[VideoSource]) -> dict[str, list[ContactEvent]]:
        """Events of every video in ``sources``, fitting one model per participant (or one for Kilter)."""
        return {s.video_id: self.detect(track, s) for s in sources}

    def labeled(self, sources: Sequence[VideoSource]) -> dict[str, list[LabeledEvent]]:
        """Labels of the videos (loaded with the video data)."""
        return {s.video_id: self._base(s).labeled for s in sources}

    def _base(self, source: VideoSource) -> VideoData:
        """Frame count, frame rate, holds and labels of a video (cached)."""
        d = self._data.get(source.video_id)
        if d is None:
            info = video_info(source.video)
            labeled = (wayup.load_hold_usage(source.labels, source.video_id, info.num_frames)
                       if source.labels is not None and source.labels.exists() else [])
            d = VideoData(source, info.num_frames, float(info.fps), wayup.load_holds(source.holds), labeled)
            self._data[source.video_id] = d
        return d


def _check_frames(video_id: str, what: str, n: int, expected: int) -> None:
    if n != expected:
        raise ValueError(f"{video_id}: {what} has {n} frames, video {expected}")
