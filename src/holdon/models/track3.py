"""End-to-end Track 3 run on The Way Up: distance files -> threshold rule -> LOPO-tuned events -> metrics.

Called by ``scripts/run_track3.py``; kept here so the script only parses arguments. The rule is
``holdon.models.rules.track3_events`` (the Track 1 rule on 3D distances in metres); its parameters are
tuned with leave-one-participant-out CV exactly as Track 1 (``holdon.models.track1_tuning.lopo_tune``):
for every fold the grid of ``configs/track3.yaml`` is scored on the training participants only and the
best config is applied to the held-out participant.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from holdon.data import wayup
from holdon.data.external import Distance3D, load_distance3d
from holdon.data.video import video_info
from holdon.data.wayup import Hold
from holdon.evaluation import grouped
from holdon.features import kilter3d
from holdon.evaluation.grouped import experience_groups, load_experience
from holdon.evaluation.matching import match_events
from holdon.evaluation.metrics import FEET, HANDS, evaluate, macro_metrics, objective_value, video_counts
from holdon.evaluation.report import breakdown_report, load_ground_truth, metrics_table, threshold_label
from holdon.events import LIMBS, ContactEvent, write_events
from holdon.models.rules import smooth_distances, track3_events
from holdon.models.track1_tuning import expand_grid, lopo_tune

logger = logging.getLogger(__name__)


def smoothed_copy(d: Distance3D, window: int) -> Distance3D:
    """The distance file with every limb's (T, H) distances median-smoothed over ``window`` frames."""
    if window <= 1:
        return d
    dist = np.stack([smooth_distances(d.limb(limb), window) for limb in LIMBS], axis=1)
    return replace(d, dist=dist.astype(np.float32))


ERROR_KINDS: tuple[str, ...] = (
    "TP",
    "FP: right hold, timing off",       # the limb does touch that hold then, tIoU below the threshold
    "FP: wrong hold",                   # the limb touches another hold at that time
    "FP: no contact",                   # the limb touches nothing at that time
    "FN: right hold, timing off",
    "FN: another hold predicted",
    "FN: no body",                      # WHAM has no body in more than half of the event
    "FN: too far",                      # nothing predicted for the limb: distance above the threshold
    "FN: wall push w",                  # never predicted by any track
)


def _overlaps(a: ContactEvent, b: ContactEvent) -> bool:
    return min(a.end_frame, b.end_frame) >= max(a.start_frame, b.start_frame)


def error_breakdown(
    pred: Sequence[ContactEvent], gt: Sequence[ContactEvent], d: Distance3D, threshold: float,
) -> Counter:
    """Count matched events and classify every unmatched prediction / ground-truth event of one video
    (``ERROR_KINDS``) at one tIoU threshold."""
    pairs = match_events(pred, gt, threshold)
    hit_p = {i for i, _, _ in pairs}
    hit_g = {j for _, j, _ in pairs}
    out: Counter = Counter(TP=len(pairs))
    for i, p in enumerate(pred):
        if i in hit_p:
            continue
        same = [g for g in gt if g.limb == p.limb and _overlaps(p, g)]
        out["FP: right hold, timing off" if any(g.hold_id == p.hold_id for g in same)
            else "FP: wrong hold" if same else "FP: no contact"] += 1
    for j, g in enumerate(gt):
        if j in hit_g:
            continue
        if g.hold_id == wayup.WALL_HOLD_ID:
            out["FN: wall push w"] += 1
            continue
        same = [p for p in pred if p.limb == g.limb and _overlaps(p, g)]
        seg = d.limb(g.limb)[g.start_frame:g.end_frame + 1, d.hold_ids.index(g.hold_id)]
        if any(p.hold_id == g.hold_id for p in same):
            out["FN: right hold, timing off"] += 1
        elif np.isnan(seg).mean() > 0.5:
            out["FN: no body"] += 1
        elif same:
            out["FN: another hold predicted"] += 1
        else:
            out["FN: too far"] += 1
    return out


def hold_spacing_px(holds: Sequence[Hold]) -> tuple[float, float]:
    """Median distance from each hold box centre to the nearest other one, and median box size
    (square root of the area), in pixels."""
    b = np.array([[h.x1, h.y1, h.x2, h.y2] for h in holds], dtype=np.float64)
    c = np.column_stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2])
    dist = np.linalg.norm(c[:, None] - c[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(np.median(dist.min(axis=1))), float(np.median(np.sqrt((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))))


def errors_report(
    preds: Mapping[str, Sequence[ContactEvent]], gt: Mapping[str, Sequence[ContactEvent]],
    dists: Mapping[str, Distance3D], holds: Mapping[str, Sequence[Hold]], threshold: float, title: str,
    predictions: str = "Held-out predictions (LOPO)", frame_size: str = "720×1280",
) -> list[str]:
    """Markdown: error kinds per route at one tIoU threshold, and hold density per route.

    ``predictions`` describes where the predictions come from, ``frame_size`` the video size of the pixels.
    """
    routes = sorted({grouped.route_of(v) for v in gt})
    counts = {r: Counter() for r in routes}
    spacing: dict[str, list[tuple[int, float, float]]] = {r: [] for r in routes}
    for vid in gt:
        r = grouped.route_of(vid)
        counts[r] += error_breakdown(preds.get(vid, []), gt[vid], dists[vid], threshold)
        spacing[r].append((len(holds[vid]), *hold_spacing_px(holds[vid])))
    lines = [f"# {title}", "",
             f"{predictions}, tIoU {threshold_label(threshold)}. Unmatched events are classified "
             "by what the same limb does at the same time in the ground truth (FP) or in the predictions (FN).",
             "", "| Kind | " + " | ".join(routes) + " | all |", "|" + " --- |" * (len(routes) + 2)]
    for kind in ERROR_KINDS:
        lines.append(f"| {kind} | " + " | ".join(str(counts[r][kind]) for r in routes)
                     + f" | {sum(counts[r][kind] for r in routes)} |")
    lines += ["", f"Hold density (medians over the route's videos; pixels in the {frame_size} video):", "",
              "| Route | holds per video | nearest other hold (centre distance) | box size |",
              "| --- | --- | --- | --- |"]
    for r in routes:
        s = np.array(spacing[r])
        lines.append(f"| {r} | {np.median(s[:, 0]):.0f} | {np.median(s[:, 1]):.1f} | {np.median(s[:, 2]):.1f} |")
    return lines


def load_wayup(root: Path, dist_dir: Path) -> tuple[dict, dict[str, Distance3D], dict[str, list[Hold]]]:
    """Labelled events, distance files and holds of the 22 The Way Up videos (frame counts checked)."""
    frames: dict[str, int] = {}
    labeled = load_ground_truth(root, lambda rec, route: frames.setdefault(
        wayup.video_id(rec, route), video_info(wayup.video_path(root, rec, route)).num_frames))
    dists, holds = {}, {}
    for vid in labeled:
        rec, route = vid.rsplit("_", 1)
        holds[vid] = wayup.load_holds(root / rec / f"{route}_routeAnnotation.json")
        d = load_distance3d(dist_dir / f"{vid}.npz")
        if d.num_frames != frames[vid]:
            raise ValueError(f"{vid}: distance file has {d.num_frames} frames, video {frames[vid]}")
        dists[vid] = d
    return labeled, dists, holds


def make_predictor(dists: Mapping[str, Distance3D], configs: Sequence[Mapping[str, Any]], fps: float = wayup.FPS):
    """``predict(video_id, config) -> events`` with the distances pre-smoothed once per window of ``configs``."""
    windows = sorted({int(c.get("smoothing_frames", 1)) for c in configs})
    smoothed = {(vid, w): smoothed_copy(d, w) for vid, d in dists.items() for w in windows}

    def predict(vid: str, c: Mapping[str, Any]) -> list[ContactEvent]:
        w = int(c.get("smoothing_frames", 1))
        if (vid, w) not in smoothed:
            smoothed[(vid, w)] = smoothed_copy(dists[vid], w)
        return track3_events(smoothed[(vid, w)], {**c, "smoothing_frames": 1}, float(fps))

    return predict


def run_track3(cfg: dict[str, Any], eval_cfg: Mapping[str, Any], paths: Mapping[str, Any]) -> Path:
    """Run Track 3 with ``configs/track3.yaml`` and return the output folder.

    Writes to ``<results>/track3/<distance_version>_<run_name>/``: ``events_lopo.csv`` (held-out
    predictions of every video), ``config.yaml``, ``chosen_params.csv`` (config picked per fold) and
    ``metrics.md`` (the ``scripts/evaluate.py`` report plus the untuned default config) and ``errors.md``
    (``errors_report`` at the strictest tIoU threshold).
    """
    version = cfg.get("distance_version") or paths["versions"]["distance3d"]
    if not version:
        raise ValueError("No distance version: set versions.distance3d in configs/paths.yaml")
    cfg["distance_version"] = version
    thresholds = [float(t) for t in eval_cfg["tiou_thresholds"]]
    root = Path(paths["raw"]["wayup"])
    dist_dir = Path(paths["processed"]["distance3d"]) / version
    out_dir = Path(paths["results"]) / "track3" / f"{version}_{cfg['run_name']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    labeled, dists, holds = load_wayup(root, dist_dir)
    videos = {vid: vid.rsplit("_", 1)[0] for vid in labeled}
    gt = {vid: [le.event for le in labeled[vid]] for vid in labeled}

    tuning = cfg["tuning"]
    grid = dict(tuning["grid"])
    configs = expand_grid(cfg, grid)
    predict = make_predictor(dists, configs)
    logger.info("%s: %d videos, %d configs per fold", version, len(videos), len(configs))

    result = lopo_tune(videos, predict, gt, configs, list(grid), wayup.participant_of, thresholds,
                       tuning["objective"])
    preds = result.test_predictions

    write_events([e for vid in labeled for e in preds[vid]], out_dir / "events_lopo.csv")
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    with (out_dir / "chosen_params.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["test_participant", *grid])
        writer.writeheader()
        for p, values in sorted(result.chosen.items()):
            writer.writerow({"test_participant": p, **values})

    exp = eval_cfg.get("experience")
    groups = (experience_groups(load_experience(root / exp["form"], exp["column"]), exp["min_participants"])
              if exp else None)
    lines = breakdown_report(preds, labeled, thresholds,
                             title=f"Track 3 — {version}, {cfg['run_name']} (3D distance rule, LOPO)",
                             experience_groups=groups)
    default = {vid: predict(vid, cfg) for vid in labeled}
    lines += ["", "## Untuned default config (`configs/track3.yaml`, no LOPO)", "",
              *metrics_table([(name, evaluate(default, gt, thresholds, limbs))
                              for name, limbs in (("all", None), ("hands", HANDS), ("feet", FEET))], thresholds)]
    lines += ["", f"## Config chosen per fold (objective {tuning['objective']}, {len(result.chosen)} folds)", "",
              "| Held-out participant | " + " | ".join(grid) + " |", "|" + " --- |" * (len(grid) + 1)]
    for p, values in sorted(result.chosen.items()):
        lines.append(f"| {p} | " + " | ".join(str(values[k]) for k in grid) + " |")
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    errors = errors_report(preds, gt, dists, holds, thresholds[-1],
                           title=f"Track 3 errors — {version}, {cfg['run_name']}")
    (out_dir / "errors.md").write_text("\n".join(errors) + "\n", encoding="utf-8")
    logger.info("wrote %s", out_dir)
    return out_dir


def run_track3_kilter(cfg: dict[str, Any], eval_cfg: Mapping[str, Any], paths: Mapping[str, Any],
                      kilter_version: str) -> Path:
    """Cross-dataset test: tune Track 3 on all 22 The Way Up videos, apply it unchanged to the Kilter clips.

    The grid of ``configs/track3.yaml`` is scored on every The Way Up video (no Kilter data is used for
    tuning); the best config predicts the Kilter clips that have a distance file in ``kilter_version``.
    Writes ``<results>/track3/<kilter_version>_<run_name>/``: ``events.csv``, ``config.yaml`` (with the
    chosen values), ``metrics.md`` (the ``scripts/evaluate.py`` report, routes r1-r6) and ``errors.md``.
    """
    version = cfg.get("distance_version") or paths["versions"]["distance3d"]
    thresholds = [float(t) for t in eval_cfg["tiou_thresholds"]]
    wayup_root, kilter_root = Path(paths["raw"]["wayup"]), Path(paths["raw"]["kilter"])
    dist_root = Path(paths["processed"]["distance3d"])
    out_dir = Path(paths["results"]) / "track3" / f"{kilter_version}_{cfg['run_name']}"
    out_dir.mkdir(parents=True, exist_ok=True)

    labeled, dists, _ = load_wayup(wayup_root, dist_root / version)
    gt = {vid: [le.event for le in labeled[vid]] for vid in labeled}
    tuning = cfg["tuning"]
    grid = dict(tuning["grid"])
    configs = expand_grid(cfg, grid)
    predict = make_predictor(dists, configs)
    scores = [objective_value(macro_metrics(video_counts(predict(v, c), gt[v], thresholds) for v in labeled),
                              tuning["objective"]) for c in configs]
    best = configs[int(np.argmax(scores))]
    chosen = {k: _dotted(best, k) for k in grid}
    logger.info("tuned on %d The Way Up videos (%s %.3f): %s", len(labeled), tuning["objective"], max(scores), chosen)

    k_labeled, k_dists, k_holds, k_sizes = {}, {}, {}, set()
    for path in sorted((dist_root / kilter_version).glob("*.npz")):
        d = load_distance3d(path)
        clip = d.video_id
        info = video_info(kilter_root / "clips" / f"{clip}.mp4")
        n = info.num_frames
        k_sizes.add(f"{info.width}×{info.height}")
        if d.num_frames != n:
            raise ValueError(f"{clip}: distance file has {d.num_frames} frames, clip {n}")
        k_dists[clip] = d
        k_labeled[clip] = wayup.load_hold_usage(kilter_root / "labels" / f"{clip}_holdUsage.csv", clip, n)
        k_holds[clip] = wayup.load_holds(kilter_root / "annotations" / f"{kilter3d.route_of(clip)}_routeAnnotation.json")
    if not k_dists:
        raise ValueError(f"no distance files in {dist_root / kilter_version}")
    k_size = " / ".join(sorted(k_sizes))
    k_predict = make_predictor(k_dists, [best])
    preds = {clip: k_predict(clip, best) for clip in k_dists}
    k_gt = {clip: [le.event for le in k_labeled[clip]] for clip in k_labeled}

    write_events([e for clip in preds for e in preds[clip]], out_dir / "events.csv")
    (out_dir / "config.yaml").write_text(yaml.safe_dump({**cfg, **chosen, "kilter_version": kilter_version},
                                                        sort_keys=False), encoding="utf-8")
    lines = breakdown_report(preds, k_labeled, thresholds,
                             title=f"Track 3 on Kilter — {kilter_version}, {cfg['run_name']} "
                                   f"(tuned on The Way Up {version}, no Kilter tuning)")
    wayup_m = macro_metrics(video_counts(predict(v, best), gt[v], thresholds) for v in labeled)
    lines += ["", "## Config (tuned on all 22 The Way Up videos)", "",
              "| " + " | ".join(grid) + " |", "|" + " --- |" * len(grid),
              "| " + " | ".join(str(chosen[k]) for k in grid) + " |", "",
              "Same config on The Way Up (in-sample, for reference; the LOPO numbers are in "
              f"`track3/{version}_{cfg['run_name']}`):", "",
              *metrics_table([("The Way Up, all", wayup_m)], thresholds)]
    (out_dir / "metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    errors = errors_report(preds, k_gt, k_dists, k_holds, thresholds[-1],
                           title=f"Track 3 errors on Kilter — {kilter_version}, {cfg['run_name']}",
                           predictions="Config tuned on The Way Up, applied unchanged", frame_size=k_size)
    (out_dir / "errors.md").write_text("\n".join(errors) + "\n", encoding="utf-8")
    logger.info("wrote %s", out_dir)
    return out_dir


def _dotted(cfg: Mapping[str, Any], key: str) -> Any:
    node: Any = cfg
    for part in key.split("."):
        node = node[part]
    return node
