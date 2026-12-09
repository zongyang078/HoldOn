# Reproducing results

Every command runs from the repository root inside the project environment (README "Quick start").
Inputs come from the team Drive: `wayup.zip` / `kilter.zip` (install with `scripts/install_data.py`) and
the derived-data versions named in `configs/paths.yaml` → `versions`, downloaded into the same paths
under `data/`. Outputs under `results/<track>/` are git-ignored; the tables quoted in
[final_report.md](final_report.md) are copied to `results/tables/`.

## The Way Up

| Result | Command | Output |
| --- | --- | --- |
| Hold boxes on first/last frames (sanity check) | `python3 scripts/check_alignment.py` | `results/alignment/` |
| 2D pose (GPU, own environment) | [external/pose2d/README.md](../external/pose2d/README.md) | `data/interim/pose2d/<version>/` |
| Track 1, RTMW wrist/ankle | `python3 scripts/tune_track1.py` | `results/track1/rtmw-x-384_2026-11-18_wrist_ankle/metrics.md` |
| Track 1, fingertip/toe | `python3 scripts/tune_track1.py --keypoints fingertip_toe` | `results/track1/…_fingertip_toe/` |
| Track 1, ViTPose (paper setting) | `python3 scripts/tune_track1.py --pose-version vitpose-plus-huge_2026-11-18` | `results/track1/vitpose-plus-huge_2026-11-18_wrist_ankle/` |
| Track 1, untuned rule (no LOPO) | `python3 scripts/run_track1.py` | `results/track1/<run>/events.csv` |
| Minimum-duration study (Tracks 1 and 3) and the short-contact rule (~15 min CPU) | `python3 scripts/min_duration_study.py` | `results/tables/min_duration_study.md`, `results/figures/min_duration_sweep.png` |
| Track 1 + short-contact rule (one hold per limb) | `python3 scripts/tune_track1.py --keypoints fingertip_toe --short-contacts` | `results/track1/…_fingertip_toe_short/` |
| Pose selection figure (climber vs belayer) | `python3 scripts/make_track1_figures.py` (after the fingertip/toe run) | `results/figures/pose_selection_fix.jpg` |
| Track 2 v1, SVM on 2D overlap + stillness (CPU, ~3 min) | `python3 scripts/run_track2.py` | `results/track2/rtmw-x-384_2026-11-18_v1/metrics.md` |
| Track 2 v2, SVM + 3D distance features (CPU, ~3 min; needs distance files) | `python3 scripts/run_track2.py --config configs/track2_v2.yaml` | `results/track2/rtmw-x-384_2026-11-18_v2/metrics.md` |
| Track 2 v3 (final Track 2), gradient-boosted trees on 2D + 3D cues (CPU, ~10 min) | `python3 scripts/run_track2.py --config configs/track2_v3.yaml` | `results/track2/rtmw-x-384_2026-11-18_v3/metrics.md` |
| Track 2 ablation: remove 2D overlap, stillness, context, 3D one at a time (CPU, ~20 min) | `python3 scripts/run_ablation.py --config configs/track2_v2.yaml` | `results/tables/track2_ablation.md`, `results/track2/…_v2-no-*/` |
| Ablation of Track 2 v3 (CPU, ~1 h) | `python3 scripts/run_ablation.py --config configs/track2_v3.yaml --out results/tables/track2_v3_ablation.md` | `results/tables/track2_v3_ablation.md` |
| Track 2 v2 / v3 on Kilter | `python3 scripts/compare_tracks.py --tracks 2 --datasets kilter --pipeline configs/pipeline_v3.yaml --out <scratch file>` (v2: the same with `configs/track2_v2.yaml`) | `results/tables/track2_kilter.md` (both runs pasted together) |
| Grouped analysis of all tracks (hands/feet, occlusion, route, experience, error kinds) | `python3 scripts/grouped_analysis.py "Track 1=results/pipeline/wayup/track1_events.csv" …` (after `compare_tracks.py`; command in the table header) | `results/tables/grouped_analysis.md` |
| Failure-case gallery (Track 2 v1 by default) | `python3 scripts/make_failure_gallery.py` | `results/tables/track2_v1_failures.md`, `results/figures/track2_v1_failure_gallery.png` |
| Track 3 wall pose and focal length | `python3 scripts/wall_pose.py` | `results/tables/track3_wall_pose.md` |
| WHAM (GPU, Colab) | [external/wham/README.md](../external/wham/README.md) | `data/interim/wham/<version>/` |
| Track 3 distance files | `python3 scripts/make_distance3d.py --wham-dir data/interim/wham/<version>` | `data/processed/distance3d/wham3d_<date>/` |
| Track 3 depth-anchoring comparison | `python3 scripts/check_depth_anchor.py --wham-dir data/interim/wham/<version>` | `results/tables/track3_depth_anchor.md` |
| Track 3, 3D distance rule (LOPO-tuned) | `python3 scripts/run_track3.py` | `results/track3/wham3d_2026-12-03_rule/metrics.md`, `errors.md` |
| All tracks on one video (fitted without its participant) | `python3 scripts/detect_contacts.py --video p3_orange` | `results/pipeline/p3_orange/` (`track<N>_events.csv`, `summary.md`) |
| Three-track comparison, The Way Up + Kilter (CPU, ~20 min) | `python3 scripts/compare_tracks.py` | `results/tables/track_comparison.md`, `results/pipeline/<dataset>/` |
| Demo clip of one video: every track on the video, status table, moving timeline (1920x1080) | `python3 scripts/make_demo.py --video p5_orange --start 37 --end 57` | `results/videos/demo_p5_orange_37-57s.mp4`, `results/figures/timeline_p5_orange.png` |
| Demo video (parts of `configs/demo.yaml`, Track 2 v3; reuses the events cached by `compare_tracks.py --pipeline configs/pipeline_v3.yaml`, else fits the tracks first, ~10 min; ~30 s to render) | `python3 scripts/assemble_demo.py` (the earlier 95 s version: `--config configs/demo_v1.yaml`) | `results/videos/holdon_demo.mp4` (Drive: `results/demo_<date>/`) |
| Report summary figures: pipeline diagram, three-track F1, Track 3 depth anchoring, Track 2 ablation (seconds, from the tables above) | `python3 scripts/make_report_figures.py` | `results/figures/report_*.png`, `results/figures/min_duration_sweep.png` (redrawn from its table) |
| Score any run (all / hands / feet, route, occlusion, experience) | `python3 scripts/evaluate.py results/<track>/<run>/events_lopo.csv` | `metrics.md` next to the events file (`--out` to rename) |

## Kilter

The labelled data is in `kilter.zip`; the first four rows rebuild it from the iPhone originals (recorder only).

| Step | Command | Output |
| --- | --- | --- |
| Manifest and clip conversion (macOS: avconvert + ffmpeg) | `python3 scripts/convert_kilter.py --init`, edit `manifest.csv`, then `python3 scripts/convert_kilter.py` | `data/raw/kilter/clips/` |
| Board outline and hold boxes per route | `python3 scripts/annotate_kilter_holds.py` | `data/raw/kilter/annotations/` |
| Contact labels per clip | `python3 scripts/label_kilter.py <clip_id>` (no argument: label status) | `data/raw/kilter/labels/` |
| Share archive | `python3 scripts/package_kilter.py` | `data/share/kilter.zip` + `.sha256` |
| Track 3 board pose (two planes) | `python3 scripts/kilter_wall_pose.py` | `results/tables/track3_kilter_wall_pose.md` |
| WHAM on the Kilter climbs (Colab T4, ~30 min) | `external/wham/wham_colab.ipynb` cells 0-6, then K1-K2 | `data/interim/wham/wham-kilter-f1065_<date>/` |
| Track 3 distance files on Kilter | `python3 scripts/make_distance3d.py --dataset kilter --wham-dir data/interim/wham/wham-kilter-f1065_2026-12-05 --name wham3d-kilter-f1065` | `data/processed/distance3d/wham3d-kilter-f1065_<date>/` |
| Track 3 cross-dataset test (tuned on all of The Way Up, applied unchanged) | `python3 scripts/run_track3.py --kilter-version wham3d-kilter-f1065_2026-12-05` | `results/track3/wham3d-kilter-f1065_2026-12-05_rule/` |
| 2D pose on the Kilter climbs (own environment; CPU is enough, ~8k frames) | `python3 external/pose2d/run_pose2d.py --model rtmw --dataset kilter` (and `--model vitpose` for WHAM) | `data/interim/pose2d/<model>-kilter_<date>/` |
| Hold detection (HSV LED colour) vs manual boxes | `python3 scripts/detect_kilter_holds.py` | `results/tables/kilter_hold_detection.md`, `results/figures/kilter_hold_detection_r4.jpg` |
| Track 1 cross-dataset test (tuned on all of The Way Up, applied unchanged) | `python3 scripts/kilter_track1.py --keypoints fingertip_toe` (also `--keypoints wrist_ankle`) | `results/track1/rtmw-x-384-kilter_2026-12-04_<keypoints>/metrics.md` |
| Track 1 cross-dataset test, ViTPose | `python3 scripts/kilter_track1.py --pose-version vitpose-plus-huge_2026-11-18 --kilter-pose-version vitpose-plus-huge-kilter_2026-12-04 --keypoints wrist_ankle` | `results/track1/vitpose-plus-huge-kilter_2026-12-04_wrist_ankle/` |
| Track 1 cross-dataset test + short-contact rule | `python3 scripts/kilter_track1.py --keypoints fingertip_toe --short-contacts` | `results/track1/rtmw-x-384-kilter_2026-12-04_fingertip_toe_short/` |

## Data maintenance

| Task | Command |
| --- | --- |
| Rebuild `wayup.zip` from the original `dataset.zip` (deterministic) | `python3 scripts/package_wayup.py`, then update `shared.wayup_zip_sha256` in `configs/paths.yaml` |
| Rebuild `kilter.zip` | `python3 scripts/package_kilter.py`, then update `shared.kilter_zip_sha256` |
