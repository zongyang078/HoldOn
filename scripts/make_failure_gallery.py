"""Failure-case gallery of a track on The Way Up: error counts by kind and one picture per example.

Reads a track's held-out events (default: Track 2 v1, ``results/track2/<run>/events_lopo.csv``), sorts its
errors with ``holdon.evaluation.failures`` and writes

- ``results/tables/<name>_failures.md``: counts by kind (hands / feet) and the gallery cases with times;
- ``results/figures/<name>_failure_gallery.png``: one crop per case at the middle of the error, with the
  labelled hold (orange), the predicted hold (magenta) and the limb's fingertip / toe keypoints (red).

    python3 scripts/make_failure_gallery.py [--events results/track2/rtmw-x-384_2026-11-18_v1/events_lopo.csv]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from holdon.config import load_config  # noqa: E402
from holdon.data import wayup  # noqa: E402
from holdon.data.external import distance3d_path, load_distance3d, load_pose2d, pose2d_path  # noqa: E402
from holdon.data.video import read_frame, video_info  # noqa: E402
from holdon.evaluation.failures import (  # noqa: E402
    FN_KINDS, FP_KINDS, Failure, all_failures, failure_counts, gallery_cases, labelled_closer_in_3d,
)
from holdon.evaluation.report import load_ground_truth  # noqa: E402
from holdon.events import read_events  # noqa: E402
from holdon.models.rules import LIMB_KEYPOINTS  # noqa: E402
from holdon.visualization.overlay import GT_COLOR, KEYPOINT_COLOR, PRED_COLOR, highlight_holds  # noqa: E402

# (error, kind) -> how many examples the gallery shows
GALLERY = {("fp", "extra"): 3, ("fp", "wrong_hold"): 2, ("fn", "missed"): 2, ("fn", "wrong_hold"): 1}
KIND_TEXT = {
    ("fp", "extra"): "false contact: no labelled contact of this limb",
    ("fp", "wrong_hold"): "false contact: labelled on another hold",
    ("fp", "split"): "false contact: one contact reported in pieces",
    ("fn", "missed"): "missed: nothing predicted for this limb",
    ("fn", "wrong_hold"): "missed: predicted on another hold",
    ("fn", "merged"): "missed: merged with the next contact on the hold",
    ("fn", "short"): "missed: contact shorter than 1 s",
    ("fn", "wall_push"): "missed: wall push (never predicted)",
}


def case_frame(f: Failure) -> int:
    """The frame shown for a failure: middle of the overlap with ``other`` if any, else of the event."""
    a, b = f.event.start_frame, f.event.end_frame
    if f.other is not None:
        a, b = max(a, f.other.start_frame), min(b, f.other.end_frame)
    return (a + b) // 2


def render_case(f: Failure, root: Path, pose_dir: Path, half: int = 170) -> np.ndarray:
    """RGB crop of one failure (``2 * half`` px square around the involved holds and keypoints)."""
    vid = f.event.video_id
    rec, route = vid.rsplit("_", 1)
    t = case_frame(f)
    frame = read_frame(wayup.video_path(root, rec, route), t)
    holds = wayup.load_holds(root / rec / f"{route}_routeAnnotation.json")
    by_id = {h.hold_id: h for h in holds}
    gt_hold = f.event.hold_id if f.error == "fn" else (f.other.hold_id if f.other else None)
    pred_hold = f.event.hold_id if f.error == "fp" else (f.other.hold_id if f.other else None)
    if gt_hold:
        frame = highlight_holds(frame, holds, [gt_hold], GT_COLOR, thickness=4, pad=6)
    if pred_hold:
        frame = highlight_holds(frame, holds, [pred_hold], PRED_COLOR, thickness=3, pad=1)
    pose = load_pose2d(pose2d_path(pose_dir, vid))
    names = list(pose.keypoint_names)
    idx = [names.index(n) for n in LIMB_KEYPOINTS["fingertip_toe"][f.event.limb] if n in names]
    pts = pose.keypoints[t, idx].astype(float)
    pts[pose.scores[t, idx] < 1.5] = np.nan
    for x, y in pts:
        if np.isfinite(x) and np.isfinite(y):
            cv2.circle(frame, (int(x), int(y)), 5, KEYPOINT_COLOR, -1, cv2.LINE_AA)
    centres = [((h.x1 + h.x2) / 2, (h.y1 + h.y2) / 2) for h in (by_id.get(gt_hold), by_id.get(pred_hold)) if h]
    centres += [tuple(p) for p in pts if np.isfinite(p).all()]
    cx, cy = np.mean(centres, axis=0) if centres else (frame.shape[1] / 2, frame.shape[0] / 2)
    H, W = frame.shape[:2]
    x0 = int(np.clip(cx - half, 0, max(W - 2 * half, 0)))
    y0 = int(np.clip(cy - half, 0, max(H - 2 * half, 0)))
    crop = frame[y0:y0 + 2 * half, x0:x0 + 2 * half]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)


def caption(f: Failure, fps: float) -> str:
    """Two-line caption of a gallery case."""
    e = f.event
    limb = e.limb.replace("_", " ")
    line1 = f"{e.video_id} {e.start_frame / fps:.1f}-{e.end_frame / fps:.1f} s, {limb}"
    if f.error == "fp":
        line2 = f"predicted hold {e.hold_id}" + (f", labelled {f.other.hold_id}" if f.other else "")
    else:
        line2 = f"labelled hold {e.hold_id}" + (f", predicted {f.other.hold_id}" if f.other else "")
        if f.occluded >= 0.5:
            line2 += f", {f.occluded:.0%} occluded"
    return f"{line1}\n{line2}"


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", default="results/track2/rtmw-x-384_2026-11-18_v1/events_lopo.csv")
    parser.add_argument("--name", default="track2_v1", help="prefix of the output files")
    parser.add_argument("--title", default="Track 2 v1 (SVM on 2D cues)")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--threshold", type=float, default=0.0, help="tIoU threshold of the matching")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)

    paths = load_config(args.paths)
    root = Path(paths["raw"]["wayup"])
    pose_dir = Path(paths["interim"]["pose2d"]) / paths["versions"]["pose2d"]
    labeled = load_ground_truth(root, lambda rec, route: video_info(wayup.video_path(root, rec, route)).num_frames)
    fps = video_info(wayup.video_path(root, "p1", "green")).fps
    events = read_events(args.events)
    preds = {v: [e for e in events if e.video_id == v] for v in labeled}
    failures = all_failures(preds, labeled, fps, args.threshold)
    counts = failure_counts(failures)

    lines = [f"# Failure cases — {args.title}", "",
             f"Made by `scripts/make_failure_gallery.py` from `{args.events}` (The Way Up, held-out LOPO events), "
             f"matching at tIoU {'> 0' if args.threshold == 0 else f'≥ {args.threshold}'}. Kinds: "
             "`holdon.evaluation.failures`.", "",
             "| Error | Kind | hands | feet |", "| --- | --- | --- | --- |"]
    for error, kinds in (("fp", FP_KINDS), ("fn", FN_KINDS)):
        for kind in kinds:
            h, ft = counts.get((error, kind, "hands"), 0), counts.get((error, kind, "feet"), 0)
            lines.append(f"| {'false positive' if error == 'fp' else 'false negative'} | {KIND_TEXT[(error, kind)]} "
                         f"| {h} | {ft} |")
    fn_hand = [f for f in failures if f.error == "fn" and f.is_hand and f.kind != "wall_push"]
    if fn_hand:
        lines += ["", f"Missed hand contacts (not wall pushes): {len(fn_hand)}, median occluded fraction "
                  f"{np.median([f.occluded for f in fn_hand]):.2f}."]

    dist_dir = Path(paths["processed"]["distance3d"]) / paths["versions"]["distance3d"]
    wrong = [f for f in failures if f.kind == "wrong_hold"]
    if dist_dir.is_dir() and wrong:
        dists = {v: load_distance3d(distance3d_path(dist_dir, v)) for v in {f.event.video_id for f in wrong}}
        lines += ["", f"### Would Track 3's 3D distance pick the labelled hold? (`{dist_dir.name}`)", "",
                  "For each wrong-hold error: the share of its frames in which the limb is closer in 3D to the "
                  "labelled hold than to the predicted one.", "",
                  "| Error | limbs | errors | 3D closer to the labelled hold in most frames | median share of frames |",
                  "| --- | --- | --- | --- | --- |"]
        for error in ("fp", "fn"):
            for part, is_hand in (("hands", True), ("feet", False)):
                sel = [labelled_closer_in_3d(f, dists[f.event.video_id]) for f in wrong
                       if f.error == error and f.is_hand == is_hand]
                sel = [x for x in sel if np.isfinite(x)]
                if sel:
                    lines.append(f"| {'false positive' if error == 'fp' else 'false negative'} | {part} | "
                                 f"{len(sel)} | {sum(x > 0.5 for x in sel)} | {np.median(sel):.2f} |")

    cases = gallery_cases(failures, GALLERY)
    lines += ["", f"## Gallery ([figure](../figures/{args.name}_failure_gallery.png))", "",
              "| # | Kind | Video | Time (s) | Limb | Predicted hold | Labelled hold |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for k, f in enumerate(cases, 1):
        e = f.event
        pred_h = e.hold_id if f.error == "fp" else (f.other.hold_id if f.other else "—")
        gt_h = e.hold_id if f.error == "fn" else (f.other.hold_id if f.other else "—")
        lines.append(f"| {k} | {KIND_TEXT[(f.error, f.kind)]} | {e.video_id} | {e.start_frame / fps:.1f}–"
                     f"{e.end_frame / fps:.1f} | {e.limb.replace('_', ' ')} | {pred_h} | {gt_h} |")

    ncol = 4
    nrow = (len(cases) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 4.05 * nrow), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (k, f) in zip(axes.flat, enumerate(cases, 1)):
        ax.imshow(render_case(f, root, pose_dir))
        ax.set_title(f"{k}. {KIND_TEXT[(f.error, f.kind)]}\n{caption(f, fps)}", fontsize=7.5, loc="left")
    fig.suptitle(f"{args.title}: failure cases (orange = labelled hold, magenta = predicted hold, "
                 "red = fingertips / toes)", fontsize=9)
    fig.tight_layout(h_pad=1.2)
    fig_path = Path(paths["results"]) / "figures" / f"{args.name}_failure_gallery.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=130)
    table = Path(paths["results"]) / "tables" / f"{args.name}_failures.md"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    logging.info("wrote %s and %s", table, fig_path)


if __name__ == "__main__":
    main()
