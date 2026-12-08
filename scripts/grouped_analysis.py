"""Grouped analysis of every track on The Way Up: hands vs feet, occluded vs visible, route, experience, errors.

Reads each track's held-out events (one ``NAME=path/to/events.csv`` per track) and writes one Markdown file
with the same groups for all of them, so the tracks can be read side by side:

1. hands / feet F1 at every tIoU threshold;
2. contact-frame recall of occluded and visible frames (hands, feet);
3. F1 per route (green: fewer, larger holds; orange: more, smaller, closer holds);
4. F1 per climbing-experience group (group averages only, groups of at least two participants);
5. hand errors by kind (``holdon.evaluation.failures``) at tIoU > 0.

    python3 scripts/grouped_analysis.py "Track 1=results/pipeline/wayup/track1_events.csv" \
        "Track 2 v1=results/track2/rtmw-x-384_2026-11-18_v1/events_lopo.csv" ...
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from holdon.config import load_config
from holdon.data import wayup
from holdon.data.video import video_info
from holdon.evaluation.failures import FN_KINDS, FP_KINDS, all_failures
from holdon.evaluation.grouped import (
    by_experience, by_limb_type, by_route, experience_groups, load_experience, occlusion_frame_recall,
)
from holdon.evaluation.metrics import FEET, HANDS
from holdon.evaluation.report import load_ground_truth, threshold_label
from holdon.events import read_events

FP_TEXT = {"extra": "no labelled contact", "wrong_hold": "labelled on another hold", "split": "split contact"}
FN_TEXT = {"missed": "nothing predicted", "wrong_hold": "predicted on another hold", "merged": "merged",
           "short": "shorter than 1 s", "wall_push": "wall push"}


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tracks", nargs="+", help="NAME=events.csv, one per track")
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--out", default="results/tables/grouped_analysis.md")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)

    paths, eval_cfg = load_config(args.paths), load_config(args.eval_config)
    th = [float(t) for t in eval_cfg["tiou_thresholds"]]
    root = Path(paths["raw"]["wayup"])
    labeled = load_ground_truth(root, lambda rec, route: video_info(wayup.video_path(root, rec, route)).num_frames)
    fps = video_info(wayup.video_path(root, "p1", "green")).fps
    exp = eval_cfg["experience"]
    groups = experience_groups(load_experience(root / exp["form"], exp["column"]), exp["min_participants"])

    tracks = {}
    for spec in args.tracks:
        name, path = spec.split("=", 1)
        events = read_events(path)
        tracks[name] = {v: [e for e in events if e.video_id == v] for v in labeled}

    t_labels = [threshold_label(t) for t in th]
    sources = ", ".join(f"{n}: `{spec.split('=', 1)[1]}`" for n, spec in zip(tracks, args.tracks))
    lines = ["# Grouped analysis — The Way Up, all tracks", "",
             "Made by `scripts/grouped_analysis.py` from each track's held-out LOPO events "
             f"({sources}). "
             "F1 is the macro average over the group's videos; frame recall and error counts are pooled. "
             "Experience groups merge answers until each group has at least "
             f"{exp['min_participants']} participants; only group averages are reported.", ""]

    lines += ["## 1. Hands vs feet (F1)", "",
              "| Track | " + " | ".join(f"hands @{t}" for t in t_labels) + " | "
              + " | ".join(f"feet @{t}" for t in t_labels) + " |", "|" + " --- |" * (1 + 2 * len(th))]
    for name, preds in tracks.items():
        m = by_limb_type(preds, labeled, th)
        lines.append(f"| {name} | " + " | ".join(f"{m['hands'][t]['f1']:.3f}" for t in th) + " | "
                     + " | ".join(f"{m['feet'][t]['f1']:.3f}" for t in th) + " |")

    lines += ["", "## 2. Occluded vs visible contact frames (frame recall)", "",
              "| Track | hands occluded | hands visible | gap | feet occluded | feet visible |",
              "| --- | --- | --- | --- | --- | --- |"]
    for name, preds in tracks.items():
        h = occlusion_frame_recall(preds, labeled, HANDS)
        f = occlusion_frame_recall(preds, labeled, FEET)
        lines.append(f"| {name} | {h['occluded'].recall:.3f} | {h['visible'].recall:.3f} | "
                     f"{h['occluded'].recall - h['visible'].recall:+.3f} | {f['occluded'].recall:.3f} | "
                     f"{f['visible'].recall:.3f} |")
    h0 = occlusion_frame_recall(next(iter(tracks.values())), labeled, HANDS)
    f0 = occlusion_frame_recall(next(iter(tracks.values())), labeled, FEET)
    lines += ["", f"Frames: hands {h0['occluded'].frames} occluded / {h0['visible'].frames} visible; feet "
              f"{f0['occluded'].frames} occluded / {f0['visible'].frames} visible."]

    lines += ["", "## 3. Route (F1)", "",
              "| Track | " + " | ".join(f"green @{t}" for t in t_labels) + " | "
              + " | ".join(f"orange @{t}" for t in t_labels) + " |", "|" + " --- |" * (1 + 2 * len(th))]
    for name, preds in tracks.items():
        r = by_route(preds, labeled, th)
        lines.append(f"| {name} | " + " | ".join(f"{r['green'][t]['f1']:.3f}" for t in th) + " | "
                     + " | ".join(f"{r['orange'][t]['f1']:.3f}" for t in th) + " |")

    exp_rows = {name: by_experience(preds, labeled, groups, wayup.participant_of, th) for name, preds in tracks.items()}
    labels = list(next(iter(exp_rows.values())))
    sizes = {g: v[:2] for g, v in next(iter(exp_rows.values())).items()}
    lines += ["", f"## 4. Climbing experience (F1 @{t_labels[0]})", "",
              "| Track | " + " | ".join(f"{g} ({sizes[g][0]} participants, {sizes[g][1]} videos)" for g in labels) + " |",
              "|" + " --- |" * (1 + len(labels))]
    for name, rows in exp_rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{rows[g][2][th[0]]['f1']:.3f}" for g in labels) + " |")

    lines += ["", f"## 5. Hand errors by kind (tIoU {t_labels[0]}, pooled)", "",
              "False positives (predicted hand contacts with no match) and false negatives (labelled hand contacts "
              "with no match). \"No labelled contact\" is the pass-in-front error of 2D methods; \"labelled on "
              "another hold\" means the hand is on a hold, but the track names a neighbour.", "",
              "| Track | " + " | ".join(f"FP: {FP_TEXT[k]}" for k in FP_KINDS) + " | "
              + " | ".join(f"FN: {FN_TEXT[k]}" for k in FN_KINDS) + " |", "|" + " --- |" * (1 + len(FP_KINDS) + len(FN_KINDS))]
    for name, preds in tracks.items():
        hand = [f for f in all_failures(preds, labeled, fps) if f.is_hand]
        cells = [sum(f.error == "fp" and f.kind == k for f in hand) for k in FP_KINDS]
        cells += [sum(f.error == "fn" and f.kind == k for f in hand) for k in FN_KINDS]
        lines.append(f"| {name} | " + " | ".join(map(str, cells)) + " |")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
