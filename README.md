# Hold On — Hand/Foot–Hold Contact Detection from Monocular Climbing Video

CS 5330 Pattern Recognition and Computer Vision, Fall 2026 — Team 06 (Zongyang Li, Yen-Wei Lin, Jinghong Yang).

## Problem and objectives

Given a climbing video and the hold boxes, detect **which hand or foot touches which hold, and when**, and
output contact events, a timeline and an overlay video. 2D methods find most contacts but also report false
ones (a hand in front of a hold it does not touch). **Research question:** how far do temporal and 3D cues from
monocular video reduce those false contacts? We compare three tracks under the same leave-one-participant-out
(LOPO) splits and metrics, and test them unchanged on our own Kilter board recordings:

1. **Track 1 — 2D rule:** a fingertip/toe keypoint at a hold box for long enough is a contact.
2. **Track 2 — learned classifier:** 2D overlap, stillness, temporal context and 3D distances per candidate
   hold → SVM (v1) or gradient-boosted trees (v3, final).
3. **Track 3 — 3D rule:** WHAM body + wall pose → limb-to-hold distance in metres → the Track 1 rule.

## Results

Macro F1 at tIoU > 0 / ≥ 0.3 / ≥ 0.5; The Way Up held out by LOPO, Kilter with nothing retuned:

| Track | The Way Up (22 videos) | Kilter (14 climbs) |
| --- | --- | --- |
| 1 — 2D rule | 0.864 / 0.844 / 0.790 | 0.883 / 0.871 / 0.860 |
| 2 v1 — SVM, 2D cues | 0.915 / 0.896 / 0.853 | 0.915 / 0.915 / 0.882 |
| 2 v3 — boosted trees, 2D + 3D cues | **0.917 / 0.901 / 0.866** | **0.920 / 0.920 / 0.895** |
| 3 — 3D rule | 0.831 / 0.807 / 0.729 | 0.877 / 0.869 / 0.839 |

Temporal cues cut false hand contacts from 91 (Track 1) to 38 (Track 2); 3D cues add little overall but help
when the limb is hidden (Track 3 recalls 0.980 of occluded Kilter hand frames, Track 1 0.711). Recall is bounded:
the 2 s minimum duration of Tracks 1 and 3 leaves out **137 of the 939 contacts** (Track 2's 1 s: 40), and no
track predicts the 31 wall pushes. Full analysis, limitations and the comparison with our objectives:
**[docs/final_report.md](docs/final_report.md)**.

**Demo video** (50 s; the input phone video, the one command, then three focused clips: a hidden hand on our
Kilter board, the neighbouring-hold error and a hidden hand that only the 3D track gets right):
[HoldOn_Demo.mp4](https://drive.google.com/file/d/1NczjOwkfhuOwAqiIr7_b5lJeel409tPa/view).

## Installation and dependencies

Python 3.10+ (tested on 3.14); CPU is enough for everything in this package.

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip3 install -r requirements.txt   # pinned: numpy, pandas, opencv-python, scikit-learn, matplotlib, PyYAML, pytest; installs holdon from src/
python3 -m pytest                                       # ~170 tests, a few seconds, no data needed
```

2D pose and WHAM run in their own environments (GPU; Colab notebooks included) and only write files that the
package reads: [external/pose2d](external/pose2d/README.md), [external/wham](external/wham/README.md).
Their outputs are on the Drive, so they are not needed to reproduce the results.

## Data

| Dataset | Contents | Link |
| --- | --- | --- |
| The Way Up (Maschek & Schedl, CVPR Workshops 2025, CC BY 4.0) | 22 videos (11 recordings × 2 routes), 720×1280, 25 fps, hold boxes, wall homographies, 939 labelled contacts; the original `dataset.zip` minus the 4K copies | [wayup.zip](https://drive.google.com/file/d/1GYdSKut77Rjo-WNFYzZ4okUVW3kSMDgr/view) |
| Kilter (our recordings, test set) | 14 climbs, 6 climbers, 6 routes on a 15° LED board, iPhone converted to 1080×1920 / 25 fps (HDR→SDR, constant frame rate), two-plane board outlines, hold boxes, 222 labelled contacts; climbers anonymised as `c1`–`c6` | [kilter.zip](https://drive.google.com/file/d/1lEhQdNzN40QjHT93o8RjmFkMrG6H-b_y/view) |
| Derived data | 2D pose, WHAM output and 3D distance files, one versioned folder each with a `MANIFEST.md`; the versions used are listed in `configs/paths.yaml` → `versions` | [data/ folder](https://drive.google.com/drive/folders/14LDiwWxDYSHDEanNLgf-o8uWpW3GYr23) |

Structure, file schemas, preprocessing and labelling conventions: [docs/dataset_schema.md](docs/dataset_schema.md).
`participant_form_data.csv` (inside `wayup.zip`) holds demographics and is used for group averages only.

## Running and reproducing the results

```bash
# 1. Data: download from the links above, then
python3 scripts/install_data.py ~/Downloads/wayup.zip    # checks SHA-256, extracts to data/raw/wayup/
python3 scripts/install_data.py ~/Downloads/kilter.zip   # → data/raw/kilter/
#    and copy the version folders named in configs/paths.yaml → versions from the Drive data/ folder
#    into the same paths (data/interim/pose2d/<version>/, data/processed/distance3d/<version>/)

# 2. Each track, LOPO on The Way Up (writes results/<track>/<run>/metrics.md)
python3 scripts/tune_track1.py --keypoints fingertip_toe
python3 scripts/run_track2.py --config configs/track2_v3.yaml   # ~10 min CPU; configs/track2.yaml for v1
python3 scripts/run_track3.py

# 3. All tracks on both datasets through one interface, and contacts for one video
python3 scripts/compare_tracks.py                          # → results/tables/track_comparison.md (~20 min)
python3 scripts/detect_contacts.py --video p3_orange       # or a Kilter clip id, e.g. k07_c2_r3
```

Every table and figure in the report, with its command: [docs/reproducing.md](docs/reproducing.md).

## Modules and scripts

Package `src/holdon/` (logic; scripts only parse arguments):

| Module | Purpose |
| --- | --- |
| `data/` | loaders for The Way Up and Kilter (videos, hold boxes, labels, board outlines), archives, pose / distance file readers, LOPO splits |
| `preprocessing/` | keypoint smoothing and gap filling, wall pose from the bolt holes |
| `features/` | 2D keypoint-to-box distances, stillness, 3D limb-to-hold distances (one and two wall planes), Track 2 feature tables |
| `models/` | the shared contact rule and decoding (Tracks 1 and 3), Track 1 tuning, SVM and boosted trees (Track 2), Track 3 tuning, Kilter hold detection |
| `training/` | Track 2 nested-LOPO training and prediction |
| `evaluation/` | event matching, P / R / F1, grouped breakdowns, ablation, error kinds, recall by duration, Markdown reports |
| `visualization/` | timelines, overlay and demo frames, Kilter annotation and labelling tools |
| `pipeline.py` | system entry: fit any track on The Way Up, predict any video of either dataset |
| `events.py`, `config.py` | the shared contact-event format; YAML config loading |

Scripts `scripts/` (one task each; `configs/` holds every path and hyperparameter):

| Group | Scripts |
| --- | --- |
| Data | `install_data.py` (install a Drive archive), `package_wayup.py`, `package_kilter.py` (build the archives), `convert_kilter.py` (iPhone originals → clips), `annotate_kilter_holds.py` (board and hold boxes), `label_kilter.py` (contact labelling tool), `check_alignment.py` (hold boxes on video frames) |
| Track 1 | `tune_track1.py` (LOPO tuning; `--short-contacts` for the short-contact rule), `run_track1.py` (untuned run), `kilter_track1.py` (Kilter test, also on detected holds), `detect_kilter_holds.py` (HSV hold detection), `min_duration_study.py` (the 2 s study) |
| Track 2 | `run_track2.py` (nested LOPO; v1 / v2 / v3 by config), `run_ablation.py` (feature-group ablation) |
| Track 3 | `wall_pose.py`, `kilter_wall_pose.py` (camera and wall pose), `make_distance3d.py` (WHAM → distance files), `check_depth_anchor.py` (depth variants), `run_track3.py` (LOPO rule; `--kilter-version` for Kilter) |
| All tracks | `compare_tracks.py` (three-track table), `detect_contacts.py` (one video), `evaluate.py` (score any event file), `grouped_analysis.py`, `make_failure_gallery.py` |
| Figures and video | `make_demo.py` (overlay clip and timeline), `assemble_demo.py` (demo video), `make_track1_figures.py` (pose selection figure), `make_report_figures.py` (the report's summary figures) |

Outside the package: `external/` (pose and WHAM, own environments), `tests/` (unit tests on synthetic data,
mirroring the package), `results/tables/` and `results/figures/` (every table and figure the report cites).

## Known issues

- Short contacts are missed (2 s minimum duration for Tracks 1 and 3, 1 s for Track 2; see above), and wall
  pushes are never predicted.
- Neighbouring holds are the main remaining error of every track; Track 3 is weaker on the denser route.
- WHAM's absolute depth is unusable; Track 3 assumes the pelvis 0.20 m in front of the wall. Camera intrinsics
  are estimated (one fitted focal length for The Way Up, the lens value for Kilter).
- Kilter is a narrow test (one camera, one board angle, easy routes, 6 climbers).

Full list, including environment notes: [docs/known_issues.md](docs/known_issues.md).

## Future work and possible uses

Main next steps: choose among neighbouring holds jointly using 3D and 2D cues, apply the short-contact rule to
Tracks 2 and 3, sequence models for Track 2, wall pushes as their own class, and a learned hold detector.
The output (which hold each limb uses, and when) could support training feedback, route analysis for setters
and automatic logging of LED-board climbs from a phone video. Details:
[final report §7](docs/final_report.md#7-strengths-limitations-and-improvements).

## Documentation and team

| Document | Contents |
| --- | --- |
| [docs/final_report.md](docs/final_report.md) | methods, results, analysis, limitations, objectives, response to Phase 2 feedback |
| [docs/reproducing.md](docs/reproducing.md) | the command behind every table and figure |
| [docs/dataset_schema.md](docs/dataset_schema.md) | data layout, schemas, preprocessing |
| [docs/interfaces.md](docs/interfaces.md) | file formats exchanged between the lines and the evaluation protocol |
| [docs/known_issues.md](docs/known_issues.md) | limitations and environment notes |
| [docs/contributions.md](docs/contributions.md) | each member's contributions per phase |
| [docs/agreements.md](docs/agreements.md) | ownership, phase plan and team rules |

| Member | Line, branch | Owns |
| --- | --- | --- |
| Zongyang Li | 2D line, `feature/2d-line` | data (The Way Up, Kilter recordings and labels), 2D pose, Track 1, Kilter hold detection |
| Yen-Wei Lin | Learning line, `feature/learning-line` | evaluation, Track 2, ablation, grouped analysis, failure gallery |
| Jinghong Yang | 3D line, `feature/3d-line` | Track 3 (WHAM, wall pose, 3D distances), integration, demo video |

## License and attribution

Code: MIT ([LICENSE](LICENSE)). The Way Up dataset © Maschek & Schedl, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
our Drive copy is the unmodified processed subset. WHAM, SMPL, RTMW and ViTPose keep their own licenses; we do
not redistribute their weights.

```bibtex
@inproceedings{maschek2025wayup,
  title     = {The Way Up: A Dataset for Hold Usage Detection in Sport Climbing},
  author    = {Maschek, Anna and Schedl, David C.},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  year      = {2025},
  note      = {arXiv:2505.12854, dataset DOI 10.5281/zenodo.15196866}
}
```
