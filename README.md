# Hold On — Hand/Foot–Hold Contact Detection from Monocular Climbing Video

CS 5330 Pattern Recognition and Computer Vision, Fall 2026 — Team 06
(Zongyang Li, Yen-Wei Lin, Jinghong Yang).

Given a climbing video and hold bounding boxes, detect **which hand or foot touches which hold, and when**.
2D methods already find most contacts but also report false ones (a hand passing in front of a hold).
We ask how far temporal and 3D cues from monocular video reduce those false contacts, and compare three
tracks under the same leave-one-participant-out splits and metrics:

1. **Track 1 — classical 2D baseline:** a keypoint near a hold box for long enough is a contact (thresholds tuned with LOPO).
2. **Track 2 — learned classifier:** 2D overlap, stillness, temporal-context and Track 3's 3D distance features → SVM (v1, v2) or gradient-boosted trees (v3).
3. **Track 3 — 3D pipeline:** WHAM body + wall pose from the homography → 3D limb-to-hold distance → contact rule.

Main dataset: The Way Up (22 videos, 939 labelled contacts). Generalization test and demo: our own Kilter
board recordings (14 climbs, 222 labelled contacts).

## Results

Macro F1 over the 22 The Way Up videos, held-out LOPO predictions:

| Track | tIoU > 0 | tIoU ≥ 0.3 | tIoU ≥ 0.5 |
| --- | --- | --- | --- |
| 1 — 2D rule (RTMW fingertip/toe) | 0.864 | 0.844 | 0.790 |
| 2 v1 — SVM on 2D cues | 0.915 | 0.896 | 0.853 |
| 2 v3 — boosted trees on 2D + 3D cues | 0.917 | 0.901 | 0.866 |
| 3 — 3D distance rule | 0.831 | 0.807 | 0.729 |

Track 2 cuts false hand contacts from 91 to 38; Track 3 recalls more occluded hand frames than Track 1.
On our own Kilter recordings (14 climbs, nothing retuned) Track 1 reaches F1 0.883 / 0.871 / 0.860, and
with hold boxes detected automatically from the LED colours hands stay at F1 0.863. Track 3 reaches
0.877 / 0.869 / 0.839 there and recalls occluded hand frames at 0.980 (Track 1: 0.711); Track 2 v1
transfers best (0.915 / 0.915 / 0.882; v3 0.920 / 0.920 / 0.895).
Track 2 ablation, grouped analysis of all tracks and failure gallery: [learning-line report](docs/final_report_learning_line.md).
Breakdowns, findings and the Kilter cross-dataset test: [docs/results.md](docs/results.md); all tracks on both
datasets in one table: [track_comparison.md](results/tables/track_comparison.md).

## Quick start

```bash
# 1. Environment (Python 3.14, exact versions)
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip3 install -r requirements.txt
python3 -m pytest                                      # passes in a few seconds, no data needed

# 2. Data from the team Drive, HoldOn/data/raw/ (links below)
python3 scripts/install_data.py ~/Downloads/wayup.zip   # checks SHA-256, extracts to data/raw/wayup/
python3 scripts/install_data.py ~/Downloads/kilter.zip  # optional, Kilter test set → data/raw/kilter/

# 3. Derived data: download the version folders named in configs/paths.yaml → versions from the Drive
#    into the same paths (data/interim/pose2d/<version>/, data/processed/distance3d/<version>/)

# 4. Run the tracks (each writes metrics.md under results/<track>/<run>/)
python3 scripts/tune_track1.py --keypoints fingertip_toe   # Track 1, needs pose files
python3 scripts/run_track2.py                              # Track 2 v1, needs pose files (CPU, ~3 min)
python3 scripts/run_track2.py --config configs/track2_v3.yaml  # Track 2 v3, pose + distance files (CPU, ~10 min)
python3 scripts/run_track3.py                              # Track 3, needs distance files

# 5. All tracks through one interface (holdon.pipeline)
python3 scripts/detect_contacts.py --video p3_orange       # one video (or a Kilter clip id, e.g. k07_c2_r3)
python3 scripts/compare_tracks.py                          # all tracks x The Way Up + Kilter -> results/tables/track_comparison.md

# 6. Timelines and demo video (after step 5)
python3 scripts/make_demo.py --video p5_orange --start 37 --end 57   # overlay clip + results/figures/timeline_p5_orange.png
python3 scripts/assemble_demo.py                           # title cards + clips of configs/demo.yaml -> results/videos/holdon_demo.mp4
```

Drive: [data/](https://drive.google.com/drive/folders/14LDiwWxDYSHDEanNLgf-o8uWpW3GYr23) ·
[wayup.zip](https://drive.google.com/file/d/1GYdSKut77Rjo-WNFYzZ4okUVW3kSMDgr/view) ·
[kilter.zip](https://drive.google.com/file/d/1lEhQdNzN40QjHT93o8RjmFkMrG6H-b_y/view) ·
[deliverables/](https://drive.google.com/drive/folders/1XWcjto1pSWkWLWmeqXtztriikkjzU9bY) ·
Every other result: [docs/reproducing.md](docs/reproducing.md).

## Documentation

Each section below links its details; in addition:

- [docs/agreements.md](docs/agreements.md) — goal, ownership, phase plan and **current status**, team rules
- [docs/interfaces.md](docs/interfaces.md) — what the lines hand to each other: pose, event and distance files, evaluation protocol, data versions
- [external/pose2d](external/pose2d/README.md) (2D pose, GPU) · [external/wham](external/wham/README.md) (WHAM, Colab)
- Phase 2 [results](docs/phase2_results.md) and [report](docs/phase2_report.md) (frozen)
- Final report, 3D line sections (draft): [docs/final_report_3d_line.md](docs/final_report_3d_line.md)

## Repository layout

| Path | Contents |
| --- | --- |
| `src/holdon/` | the package: `data/` (The Way Up and Kilter loaders, archives, video I/O, pose / distance readers, LOPO splits), `preprocessing/` (keypoint smoothing, wall pose), `features/` (2D overlap, stillness, 3D distances, Track 2 tables), `models/` (shared contact rule and decoding, Track 1 / 2 / 3, Kilter hold detection), `training/` (Track 2 LOPO training), `pipeline.py` (system integration: fit any track on The Way Up, predict any video), `evaluation/` (matching, metrics, breakdowns, reports), `visualization/` (timelines, overlays, demo video frames, Kilter annotation and labeling tools), `events.py` (shared event format) |
| `scripts/` | thin command-line entry points, one per task (list with commands: [docs/reproducing.md](docs/reproducing.md)) |
| `external/` | code that runs in its own environment and writes files: `pose2d/` (RTMW, ViTPose), `wham/` (WHAM, Colab) |
| `configs/` | paths, official data versions, per-track hyperparameters (YAML) |
| `tests/` | unit tests on tiny synthetic data, mirroring `src/holdon/` |
| `results/` | `tables/` and `figures/` quoted in the docs (run folders are git-ignored) |
| `docs/` | agreements, interfaces, dataset schema, results, reproducing, known issues, contributions |

## Data

- **The Way Up** (Maschek & Schedl, CVPR Workshops 2025, CC BY 4.0): 22 videos (11 recordings × 2 routes),
  720×1280, 25 fps, 939 labelled contacts. `wayup.zip` = the original `dataset.zip` (Zenodo,
  DOI 10.5281/zenodo.15196866) minus the 22 `*_large.mp4` 4K files; nothing else changed.
- **Kilter** (our recordings): 14 climbs by 6 climbers on 6 routes of a Kilter-style LED board at 15° (one more
  climb excluded), plus one empty-board clip per route; iPhone 15 Pro on a tripod, converted to 1080×1920,
  25 fps (HDR→SDR, constant frame rate). Per route: board outline (main panel + fixed kicker, one homography
  each) and hold boxes; 222 contacts labelled in The Way Up format. [`kilter.zip`](https://drive.google.com/file/d/1lEhQdNzN40QjHT93o8RjmFkMrG6H-b_y/view) = manifest, clips,
  annotations, labels (no iPhone originals); climbers appear only as `c1`–`c6`.
- Layout, schemas, processing and labelling conventions: [docs/dataset_schema.md](docs/dataset_schema.md).
  Derived data and versioning: [docs/agreements.md](docs/agreements.md) "Data".
- `participant_form_data.csv` (inside `wayup.zip`) holds demographics: grouped analysis only, never
  individual values or links to people in videos or figures.

## Known issues

- Contacts shorter than the tuned minimum duration (2.0 s for Tracks 1 and 3, 1.0 s for Track 2) are mostly
  missed; a one-hold-per-limb rule recovers most of them for Track 1 ([docs/results.md](docs/results.md#short-contacts-and-the-2-s-minimum-duration)).
  Wall pushes (`w`) are never predicted.
- Camera intrinsics are unknown for The Way Up (one fitted focal length) and cannot be fitted from the Kilter
  board corners (estimated from the iPhone lens instead).
- Track 3 is weaker on the denser orange route (more, closer holds).

Full list: [docs/known_issues.md](docs/known_issues.md).

## Team

| Member | Line, branch | Owns |
| --- | --- | --- |
| Zongyang Li | 2D line, `feature/2d-line` | data (The Way Up, Kilter recordings and labels), 2D pose, Track 1, Kilter hold detection |
| Yen-Wei Lin | Learning line, `feature/learning-line` | evaluation, Track 2, ablation, grouped analysis, failure gallery |
| Jinghong Yang | 3D line, `feature/3d-line` | Track 3 (WHAM, wall pose, 3D distances), integration, demo video |

Per-phase contributions: [docs/contributions.md](docs/contributions.md).

## License and attribution

- **Code:** MIT License, see [LICENSE](LICENSE).
- **The Way Up dataset:** © Maschek & Schedl, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our
  Drive copy is the unmodified processed subset; all derived files are our own.
- **Third-party models:** WHAM, SMPL, RTMW (OpenMMLab), ViTPose and Ultralytics YOLO keep their own licenses;
  we do not redistribute their weights.

```bibtex
@inproceedings{maschek2025wayup,
  title     = {The Way Up: A Dataset for Hold Usage Detection in Sport Climbing},
  author    = {Maschek, Anna and Schedl, David C.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  year      = {2025},
  note      = {arXiv:2505.12854, dataset DOI 10.5281/zenodo.15196866}
}
```
