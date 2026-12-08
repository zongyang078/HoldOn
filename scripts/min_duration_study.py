"""Why LOPO picks a 2 s minimum contact duration, and a rule that recovers short contacts.

A. Sweep ``min_duration_s`` for Track 1 and Track 3: for each fixed value the other grid keys are
   LOPO-tuned as usual (``holdon.models.track1_tuning.lopo_sweep``), so every row is held out.
B. Track 1 with the short-contact rule (``holdon.models.rules.gate_events``): the grid of
   ``configs/track1.yaml`` plus ``tuning.short_contacts_grid``, LOPO-tuned, for three variants of the
   rule (one hold per limb, without that condition, with an added stillness condition).

Writes ``results/tables/min_duration_study.md`` (P / R / F1, false hand contacts, recall by contact
duration) and ``results/figures/min_duration_sweep.png``.

Usage:
    python3 scripts/min_duration_study.py [--values 0.5 0.75 1.0 1.5 2.0 2.5]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from holdon.config import load_config  # noqa: E402
from holdon.data import wayup  # noqa: E402
from holdon.data.external import load_pose2d, pose2d_path  # noqa: E402
from holdon.evaluation.duration import recall_by_duration  # noqa: E402
from holdon.evaluation.matching import match_events  # noqa: E402
from holdon.evaluation.metrics import HANDS, macro_metrics, video_counts  # noqa: E402
from holdon.evaluation.report import threshold_label  # noqa: E402
from holdon.models.track1_tuning import expand_grid, lopo_sweep, lopo_tune, track1_predictor  # noqa: E402
from holdon.models.track3 import load_wayup, make_predictor  # noqa: E402


def track1_setup(paths: dict, keypoints: str) -> tuple[dict, dict, dict, object]:
    """Track 1 base config, grid, ground truth and ``predict`` on every The Way Up video."""
    cfg = load_config("configs/track1.yaml")
    cfg["keypoints"] = keypoints
    cfg["pose_version"] = paths["versions"]["pose2d"]
    root = Path(paths["raw"]["wayup"])
    pose_dir = Path(paths["interim"]["pose2d"]) / cfg["pose_version"]
    poses, holds, gt = {}, {}, {}
    for rec in wayup.list_recordings(root):
        for route in wayup.ROUTES:
            vid = wayup.video_id(rec, route)
            poses[vid] = load_pose2d(pose2d_path(pose_dir, vid))
            holds[vid] = wayup.load_holds(root / rec / f"{route}_routeAnnotation.json")
            gt[vid] = [le.event for le in wayup.load_hold_usage(root / rec / f"{route}_holdUsage.csv", vid,
                                                                poses[vid].num_frames)]
    grid = dict(cfg["tuning"]["grid"])
    prefix = next(p for p in cfg["tuning"]["min_score_grid"] if poses[next(iter(poses))].model.startswith(p))
    grid[f"min_score.{prefix}"] = cfg["tuning"]["min_score_grid"][prefix]
    return cfg, grid, gt, track1_predictor(poses, holds)


def track3_setup(paths: dict) -> tuple[dict, dict, dict, object]:
    """Track 3 base config, grid, ground truth and ``predict`` on every The Way Up video."""
    cfg = load_config("configs/track3.yaml")
    version = cfg.get("distance_version") or paths["versions"]["distance3d"]
    labeled, dists, _ = load_wayup(Path(paths["raw"]["wayup"]), Path(paths["processed"]["distance3d"]) / version)
    grid = dict(cfg["tuning"]["grid"])
    gt = {v: [le.event for le in labeled[v]] for v in labeled}
    return cfg, grid, gt, make_predictor(dists, expand_grid(cfg, grid))


def summarize(preds: dict, gt: dict, thresholds: list[float]) -> tuple[dict, dict, int, int, int, list]:
    """Macro metrics (all, hands), false and correct hand contacts at tIoU > 0, hand count, duration recall."""
    videos = list(gt)
    m = macro_metrics(video_counts(preds[v], gt[v], thresholds) for v in videos)
    mh = macro_metrics(video_counts(preds[v], gt[v], thresholds, HANDS) for v in videos)
    fp = correct = 0
    for v in videos:
        ph = [e for e in preds[v] if e.limb in HANDS]
        n = len(match_events(ph, [e for e in gt[v] if e.limb in HANDS], 0.0))
        correct += n
        fp += len(ph) - n
    n_hands = sum(e.limb in HANDS for v in videos for e in gt[v])
    return m, mh, fp, correct, n_hands, recall_by_duration(preds, gt, wayup.FPS)


def row(name: str, summary: tuple, thresholds: list[float]) -> str:
    """One Markdown table row of ``summarize`` output."""
    m, mh, fp, correct, n_hands, bins = summary
    cells = [f"{m[t]['precision']:.3f} / {m[t]['recall']:.3f} / **{m[t]['f1']:.3f}**" for t in thresholds]
    short = [b for b in bins if b.high_s <= 2.0]
    rec_short = sum(b.recalled for b in short) / max(sum(b.contacts for b in short), 1)
    return (f"| {name} | " + " | ".join(cells) + f" | {mh[0.0]['f1']:.3f} | {fp} | {correct} of {n_hands} "
            f"| {rec_short:.2f} |")


def header(first: str, thresholds: list[float]) -> list[str]:
    """Header lines of the ``row`` table."""
    return ["| " + first + " | " + " | ".join(f"P / R / F1 @{threshold_label(t)}" for t in thresholds)
            + " | hands F1 @>0 | false hand contacts | correct hand contacts | recall of contacts < 2 s |",
            "|" + " --- |" * (len(thresholds) + 5)]


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--values", nargs="*", type=float, default=[0.5, 0.75, 1.0, 1.5, 2.0, 2.5])
    parser.add_argument("--keypoints", default="fingertip_toe", help="Track 1 keypoints")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("holdon.data.wayup").setLevel(logging.ERROR)

    paths = load_config("configs/paths.yaml")
    thresholds = [float(t) for t in load_config("configs/eval.yaml")["tiou_thresholds"]]
    tracks = {f"Track 1 ({args.keypoints})": track1_setup(paths, args.keypoints), "Track 3": track3_setup(paths)}

    lines = ["# Minimum contact duration: what the 2 s rule costs and buys", "",
             "Each row fixes `min_duration_s` and LOPO-tunes the track's other grid keys as usual (held-out "
             "predictions of all 22 The Way Up videos, macro average). *False hand contacts*: hand predictions "
             "that match no labelled contact at tIoU > 0, pooled. *Recall by duration*: share of labelled "
             "contacts (wall pushes excluded) of that length matched at tIoU > 0. "
             "Script: `scripts/min_duration_study.py`.", "",
             "The 2 s minimum duration chosen for Tracks 1 and 3 leaves out 137 of the 939 labelled contacts (23 of them wall pushes, never predicted anyway; 114 of the 908 hold contacts); the recall-by-duration tables below exclude wall pushes.", ""]
    curves = {}
    for name, (cfg, grid, gt, predict) in tracks.items():
        videos = {v: v.rsplit("_", 1)[0] for v in gt}
        logging.info("%s: sweeping %s", name, args.values)
        results = lopo_sweep(videos, predict, gt, cfg, grid, "min_duration_s", args.values, wayup.participant_of,
                             thresholds, cfg["tuning"]["objective"])
        lines += [f"## A. {name}: fixed minimum duration", ""] + header("min duration", thresholds)
        dur_rows, curves[name] = [], []
        for value, res in results.items():
            summary = summarize(res.test_predictions, gt, thresholds)
            lines.append(row(f"{value:g} s", summary, thresholds))
            m, _, fp = summary[0], summary[1], summary[2]
            curves[name].append((value, m[0.0]["precision"], m[0.0]["recall"], m[0.0]["f1"], fp))
            dur_rows.append((value, summary[5]))
        bins = dur_rows[0][1]
        lines += ["", f"Recall by labelled contact duration ({name}):", "",
                  "| min duration | " + " | ".join(f"{b.label} (n={b.contacts})" for b in bins) + " |",
                  "|" + " --- |" * (len(bins) + 1)]
        for value, dur in dur_rows:
            lines.append(f"| {value:g} s | " + " | ".join(f"{b.recall:.2f}" for b in dur) + " |")
        lines.append("")

    cfg, grid, gt, predict = tracks[f"Track 1 ({args.keypoints})"]
    videos = {v: v.rsplit("_", 1)[0] for v in gt}
    extra = dict(cfg["tuning"]["short_contacts_grid"])
    variants = {
        "plain rule (official)": ({}, {}),
        "+ short contacts, one hold per limb": (extra, {"short_contacts.exclusive": [True]}),
        "+ short contacts, without one hold per limb": (extra, {"short_contacts.exclusive": [False]}),
        "+ short contacts, one hold per limb + still": (extra, {"short_contacts.exclusive": [True],
                                                                "short_contacts.max_speed": [0.0075, 0.01]}),
    }
    lines += [f"## B. Track 1 ({args.keypoints}) with the short-contact rule (LOPO-tuned)", "",
              "Grid: `configs/track1.yaml` `tuning.grid` (+ `min_score`) plus `tuning.short_contacts_grid` and the "
              "variant's fixed settings. *One hold per limb*: a short contact is dropped if it overlaps a long "
              "contact of the same limb on another hold. *Still*: median limb speed over the contact at most "
              "`max_speed` (climber box heights per frame).", ""] + header("Variant", thresholds)
    chosen_lines = []
    for name, (add, fixed) in variants.items():
        g = {**grid, **add, **fixed}
        configs = expand_grid({**cfg, "short_contacts": dict(cfg["short_contacts"])}, g)
        logging.info("B %s: %d configs", name, len(configs))
        res = lopo_tune(videos, predict, gt, configs, list(g), wayup.participant_of, thresholds,
                        cfg["tuning"]["objective"])
        lines.append(row(name, summarize(res.test_predictions, gt, thresholds), thresholds))
        keys = [k for k in g if len(g[k]) > 1 and (k in add or k == "min_duration_s")]
        picks = ["; ".join(f"`{k}` {c[k]}" for k in keys) for c in res.chosen.values()]
        chosen_lines.append(f"- {name}: " + ", ".join(f"{p} ({picks.count(p)}×)" for p in sorted(set(picks))))
    lines += ["", f"Values chosen per fold ({len(res.chosen)} folds):", ""] + chosen_lines + [""]

    out = Path(paths["results"])
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "tables" / "min_duration_study.md").write_text("\n".join(lines) + "\n")
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 3.8), sharey=True)
    for ax, (name, rows) in zip(axes, curves.items()):
        x = [r[0] for r in rows]
        for i, (label, style) in enumerate((("precision", "--"), ("recall", ":"), ("F1", "-")), start=1):
            ax.plot(x, [r[i] for r in rows], style, marker="o", label=label)
        ax.set_title(name)
        ax.set_xlabel("minimum contact duration (s)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("macro score, tIoU > 0 (LOPO)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "figures" / "min_duration_sweep.png", dpi=150)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
