"""Train Track 2 classifiers fold by fold under the LOPO protocol.

Outer loop: leave-one-participant-out (10 folds on The Way Up, ``p2a`` + ``p2b`` together). Inside a
fold only the training participants are used to choose the decoding parameters: they are split into
``inner_folds`` participant groups, the classifier is trained on all but one group and scores the
remaining one, giving out-of-fold scores for every training row; ``threshold``, ``min_duration_s``
and ``merge_gap_frames`` are tuned on those scores. The classifier is then refit on all training
participants and applied to the held-out participant with the chosen parameters.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.pipeline import Pipeline

from holdon.data.splits import lopo_folds
from holdon.evaluation.metrics import GroundTruth
from holdon.events import ContactEvent
from holdon.features.build import FeatureTable, concat
from holdon.models.boosting import fit_hgb
from holdon.models.svm import decision_scores, fit_svm
from holdon.training.tune import best_holds, decode_all, tune_decoding

logger = logging.getLogger(__name__)


def participant_groups(participants: Sequence[int], n_groups: int) -> list[list[int]]:
    """Split participants into ``n_groups`` groups round-robin in sorted order (deterministic)."""
    ordered = sorted(set(participants))
    n = min(n_groups, len(ordered))
    if n < 2:
        raise ValueError(f"Need at least 2 participants for inner folds, got {ordered}")
    return [ordered[i::n] for i in range(n)]


CLASSIFIERS = {"svm": fit_svm, "hgb": fit_hgb}  # cfg["model"] -> fit function; its settings are cfg[model]


def fit_classifier(X: np.ndarray, y: np.ndarray, cfg: Mapping[str, Any], seed: int) -> Any:
    """Fit the per-row classifier named by ``cfg["model"]`` (default ``svm``) with ``cfg[<model>]``."""
    name = cfg.get("model", "svm")
    if name not in CLASSIFIERS:
        raise NotImplementedError(f"model {name!r}: choose one of {sorted(CLASSIFIERS)}")
    return CLASSIFIERS[name](X, y, cfg[name], seed)


def out_of_fold_scores(
    table: FeatureTable, participant_of_row: np.ndarray, n_groups: int, cfg: Mapping[str, Any], seed: int,
) -> np.ndarray:
    """(N,) classifier scores where each row is scored by a model trained without its participant group."""
    scores = np.full(len(table), np.nan)
    for g, group in enumerate(participant_groups(participant_of_row.tolist(), n_groups)):
        held = np.isin(participant_of_row, group)
        model = fit_classifier(table.X[~held], table.label[~held], cfg, seed + g)
        scores[held] = decision_scores(model, table.X[held])
    return scores


@dataclass
class FoldResult:
    """What one outer fold chose and how it did on its training participants."""

    test_participant: int
    params: dict[str, Any]
    inner_objective: float
    train_rows: int


@dataclass
class Track2Result:
    """Held-out predictions of every video plus the per-fold choices."""

    folds: list[FoldResult] = field(default_factory=list)
    test_predictions: dict[str, list[ContactEvent]] = field(default_factory=dict)
    test_scores: dict[str, np.ndarray] = field(default_factory=dict)  # video -> (rows,) scores of its table


def lopo_train_predict(
    tables: Mapping[str, FeatureTable],
    gt_by_video: Mapping[str, Sequence[GroundTruth]],
    num_frames: Mapping[str, int],
    recording_of: Mapping[str, str],
    participant_of: Callable[[str], int],
    cfg: Mapping[str, Any],
    thresholds: Sequence[float],
    fps: float,
) -> Track2Result:
    """Run the full Track 2 LOPO protocol.

    Args:
        tables: video id -> its feature table (``holdon.features.build.build_video_table``).
        gt_by_video: video id -> ground truth.
        num_frames: video id -> number of frames.
        recording_of: video id -> recording (``p2b_orange`` -> ``p2b``).
        participant_of: recording -> participant number.
        cfg: ``configs/track2.yaml`` (uses ``svm``, ``inner_folds``, ``decoding``, ``tuning``, ``seed``).
        thresholds: tIoU thresholds of the tuning objective.
        fps: video frame rate (for ``min_duration_s``).
    """
    result = Track2Result()
    for fold in lopo_folds(set(recording_of.values()), participant_of):
        train_v = [v for v in tables if recording_of[v] in fold.train]
        test_v = [v for v in tables if recording_of[v] in fold.test]
        model = fit_track2({v: tables[v] for v in train_v}, gt_by_video, num_frames,
                           {v: participant_of(recording_of[v]) for v in train_v}, cfg, thresholds, fps)
        preds, scores = predict_track2(model, {v: tables[v] for v in test_v}, num_frames, fps)
        result.test_predictions.update(preds)
        result.test_scores.update(scores)
        result.folds.append(FoldResult(fold.test_participant, model.params, model.inner_objective, model.train_rows))
        logger.info("fold p%d: %s (inner %s %.3f, %d train rows)", fold.test_participant, model.params,
                    cfg["tuning"]["objective"], model.inner_objective, model.train_rows)
    return result


@dataclass
class Track2Model:
    """A fitted Track 2 model: the classifier and the decoding parameters tuned on its training participants.

    ``svm`` holds the classifier of ``cfg["model"]`` (the SVM pipeline, or gradient-boosted trees).
    """

    svm: Pipeline | Any
    params: dict[str, Any]
    inner_objective: float
    train_rows: int


def fit_track2(
    tables: Mapping[str, FeatureTable],
    gt_by_video: Mapping[str, Sequence[GroundTruth]],
    num_frames: Mapping[str, int],
    participant_of_video: Mapping[str, int],
    cfg: Mapping[str, Any],
    thresholds: Sequence[float],
    fps: float,
) -> Track2Model:
    """Fit Track 2 on the videos of ``tables`` (one outer LOPO fold, or all of The Way Up for new data).

    Decoding parameters are tuned on out-of-fold scores over ``cfg["inner_folds"]`` participant groups,
    then the SVM is refit on every row (see the module docstring).
    """
    seed = int(cfg.get("seed", 0))
    train = concat(list(tables.values()))
    row_participant = np.array([participant_of_video[v] for v in train.video])
    oof = out_of_fold_scores(train, row_participant, int(cfg["inner_folds"]), cfg, seed)
    best = best_holds(train, oof, {v: num_frames[v] for v in tables})
    params, value = tune_decoding(best, gt_by_video, cfg["decoding"], cfg["tuning"]["grid"], thresholds,
                                  cfg["tuning"]["objective"], fps)
    return Track2Model(fit_classifier(train.X, train.label, cfg, seed), params, value, len(train))


def predict_track2(
    model: Track2Model, tables: Mapping[str, FeatureTable], num_frames: Mapping[str, int], fps: float,
) -> tuple[dict[str, list[ContactEvent]], dict[str, np.ndarray]]:
    """Events and per-row classifier scores of every video in ``tables``."""
    test = concat(list(tables.values()))
    scores = decision_scores(model.svm, test.X)
    preds = decode_all(best_holds(test, scores, {v: num_frames[v] for v in tables}), model.params, fps)
    return preds, {v: scores[test.video == v] for v in tables}
