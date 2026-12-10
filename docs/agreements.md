# Team agreements

What the team agreed on: the goal and deliverables, who owns what, the phase plan and status, and the rules
for code, data and Git. Formats and the evaluation protocol that the lines hand to each other are in
[interfaces.md](interfaces.md); data layout in [dataset_schema.md](dataset_schema.md).

CS 5330 Pattern Recognition and Computer Vision (Northeastern, Prof. Akram Bayat), Fall 2026.
Team 06: Zongyang Li (lead), Yen-Wei Lin, Jinghong Yang.

## 1. Goal and deliverables

Given a monocular climbing video and hold boxes, output contact events
`(video_id, limb, hold_id, start_frame, end_frame, score)`, a contact timeline and an overlay video.
2D methods reach high recall; their main error is false contacts (a hand passing in front of a hold, worse on
dense routes). Research question: how far can temporal and 3D cues from monocular video reduce false
contacts, especially for hands? Three tracks (README) are compared under identical splits and evaluation;
Track 2 consumes Track 3's 3D distances.

Final deliverables:

- contact-detection pipeline producing timelines and overlay videos;
- three-track comparison (P / R / F1 at tIoU > 0, ≥ 0.3, ≥ 0.5);
- ablation within Track 2 (remove 2D, stillness, 3D cues one at a time);
- grouped analysis: hands vs feet, occluded vs visible, route, climber experience;
- failure-case gallery;
- Kilter generalization test and phone-video demo;
- stretch: refine 3D pose with confirmed contacts. CIMI4D is unreachable: build nothing that depends on it.

## 2. Lines and ownership

Each person owns one line end to end and commits from their own GitHub account.

| Member, branch | Builds | Reads | Delivers ([interfaces.md](interfaces.md)) |
| --- | --- | --- | --- |
| Zongyang Li, `feature/2d-line` | data (The Way Up, Kilter recordings and labels), 2D pose export, Track 1 + fingertip/toe variant, Kilter hold detection (HSV; YOLO optional), dataset docs | — | `wayup.zip`, `kilter.zip`, pose files (§3), Track 1 events (§4) |
| Yen-Wei Lin, `feature/learning-line` | evaluation, Track 2, ablation, grouped analysis, failure gallery | pose files, distance files, events | `holdon.evaluation` + `scripts/evaluate.py` (§5), Track 2 events (§4) |
| Jinghong Yang, `feature/3d-line` | Track 3 (WHAM, wall pose, 3D distances), integration, demo video | videos, wall references, ViTPose pose files | distance files (§6), Track 3 events (§4) |

- Every track is scored only through `holdon.evaluation`.
- WHAM runs on the 2D line's ViTPose climber keypoints; Track 2 reads the distance files (`versions.distance3d`).
- Kilter is a test set only: every track applies what it tuned on The Way Up unchanged.
- Empty modules (a one-line docstring) are planned work of the owning line; fill them in, rename or delete them.

## 3. Phase plan and status

| Phase | A: 3D line (Yang) | B: 2D line (Zongyang) | C: Learning line (Lin) | Due |
| --- | --- | --- | --- | --- |
| 0 Setup | WHAM on one clip in Colab | data subset, schema docs, alignment check, loader | repo skeleton, evaluation protocol | Nov 9 |
| 1 Proposal | slides / video | slides / video | slides / video | Nov 9 |
| 2 First results | WHAM inference, wall pose, per-frame 3D distances | Track 1 vs the paper; Kilter labeling script | evaluation module; Track 2 v1 | Nov 23 |
| 3 Refinement | final 3D distances; Track 3 on Kilter; timeline / overlay visualizations | fingertip variant; Kilter labels; Kilter hold detection; cross-dataset test | Track 2 with 3D features; ablation; grouped analysis | first half of Phase 3 |
| 4 Delivery | integration; demo video | dataset description + Drive link; data unit tests | final tables; failure gallery; evaluation unit tests | **Dec 8** |

**Final status 2026-12-08** (all lines delivered). Write-up and numbers: [final_report.md](final_report.md); open problems: [known_issues.md](known_issues.md).

| Line | Done | Open |
| --- | --- | --- |
| B: 2D line | Phase 2 (pose export, Track 1 + fingertip/toe, ViTPose comparison); Kilter recorded, converted, annotated and labelled (14 clips, 222 contacts); `kilter.zip` on the Drive; Kilter 2D pose (RTMW + ViTPose, `*-kilter_2026-12-04`); Track 1 cross-dataset test (F1 0.883, no retuning); Kilter hold detection (HSV, held-out P 0.95 / R 0.76) and Track 1 on detected boxes; minimum-duration study and Track 1 short-contact rule (recall of contacts < 2 s 0.41 → 0.72) | — |
| C: Learning line | Phase 2 (evaluation module, Track 2 v1); Track 2 with 3D features (v2, SVM) and v3 (boosted trees, final Track 2, chosen on inner folds); ablation of v2 and v3; grouped analysis of all tracks; failure gallery and 3D check of wrong-hold errors; Kilter occluded-feet analysis; evaluation unit tests; learning-line report sections (`docs/final_report.md`) | — (sections merged into `final_report.md`; the comparison table and demo keep v1, v3 is reported alongside) |
| A: 3D line | depth anchoring; WHAM on all 22 videos; distance files `wham3d_2026-12-03`; Track 3 LOPO rule; Track 3 on Kilter (focal 1065 px, `wham3d-kilter-f1065_2026-12-05`, F1 0.877); integration (`holdon.pipeline`, `scripts/detect_contacts.py`, `scripts/compare_tracks.py`); multi-track timeline and overlay (`holdon.visualization.demo`, `scripts/make_demo.py`); demo video (`scripts/assemble_demo.py`, `configs/demo.yaml`, 50 s, H.264, `deliverables/demo/HoldOn_Demo.mp4`; versions `results/demo-v2_2026-12-05/` (95 s) and `results/demo-v3_2026-12-08/` (final) on the Drive); 3D-line report sections drafted (`docs/final_report.md`) | — (sections merged into `final_report.md`) |

## 4. Course requirements (Phase 3, due Dec 8)

- Code organized into reusable modules: data loading, preprocessing, feature extraction, model definition,
  training, evaluation and testing.
- Unit tests and validation on different data subsets; relevant metrics; strengths, limitations and comparison
  with the original objectives.
- Public (or instructor-accessible) GitHub repo whose README has: title and purpose; problem statement and
  objectives; environment setup and run instructions; dependencies and installation; description of each
  module and script; how to reproduce results; special considerations / known issues.
- Large data on cloud storage; link, contents, structure and every preprocessing step documented in the README.
- Regular commits with meaningful messages; branches for features / experiments; each member's contributions
  identifiable through commits and docs ([contributions.md](contributions.md)).

## 5. Code

- `python3` / `pip3` in all commands; code, comments, docs and commit messages in English.
- Python 3.10+, type hints on public functions, a docstring on every module and public function.
- Logic in `src/holdon/`; `scripts/` only parse arguments and call the package. Paths and hyperparameters in `configs/`.
- Tests: `pytest`, CPU, seconds, tiny synthetic data; never the real dataset or a GPU.
- WHAM and the 2D pose models run in their own environments and write files; the package only reads them.
- Prefer OpenCV-compatible implementations (course requirement). Ask the team before adding a heavy dependency.
- Results and analysis go into [final_report.md](final_report.md), new problems into [known_issues.md](known_issues.md), not the README.

## 6. Data

- Never commit data, videos, weights or large outputs (`data/`, `checkpoints/`, `results/` are git-ignored;
  small tables and figures are copied to `results/tables/` and `results/figures/`).
- Splits are leave-one-participant-out (`p2a` + `p2b` together); never split by random frames. Tune on
  training folds only.
- Derived data (pose, WHAM, distances, features, checkpoints) lives on the Drive under the same paths as in
  `data/`, one folder `<name>_<YYYY-MM-DD>/` per version with a `MANIFEST.md`
  ([template](drive_manifest_template.md)). Never overwrite a version; the versions every track uses are
  listed in `configs/paths.yaml` → `versions`.
- `participant_form_data.csv` (inside `wayup.zip`) holds demographics: grouped analysis only, never individual
  values or links to people in videos or figures.
- Kilter climbers appear only as `c1`–`c6`; the mapping to people stays off the repository and the Drive.
  The iPhone originals (they carry GPS location) are not shared.
- Download files to your disk; do not point `data/` at a synced Drive folder (slow, sync conflicts).

## 7. Git

- Work on your **line branch**; `main` is maintained by the team lead and nobody pushes to it directly.
- Merge your branch into `main` through a pull request at every milestone (at least before each phase deadline,
  and whenever someone needs your code). Run `python3 -m pytest` first.
- After a merge, update your branch: `git switch <your-branch> && git pull && git merge origin/main`.
- Extra short branches only for risky experiments (`exp/<topic>`) or urgent fixes to `main` (`fix/<topic>`).
- Changing anything marked FIXED in [interfaces.md](interfaces.md): say so in the PR description.

## 8. References

1. Maschek & Schedl, The Way Up, CVPR Workshops 2025 — arXiv 2505.12854
2. Shin et al., WHAM, CVPR 2024 — arXiv 2312.07531, github.com/yohanshin/WHAM
3. Goel et al., HMR 2.0 / 4D-Humans, ICCV 2023 — github.com/shubham-goel/4D-Humans
4. Tripathi et al., DECO, ICCV 2023 — github.com/sha2nkt/deco (optional Track 2 feature)
5. Yan et al., CIMI4D, CVPR 2023 — arXiv 2303.17948; Yan et al., ClimbingCap, CVPR 2025 — arXiv 2503.21268
6. Bakar et al., Training-Free Hold-Usage Detection with Foundation Pose Models, arXiv 2609.30026 (protocol
   reference only; its result tables are internally inconsistent, do not treat its numbers as a target)

Tools: rtmlib (RTMW / RTMPose), ViTPose (HuggingFace transformers), WHAM + SMPL, Ultralytics YOLO, OpenCV,
PyTorch, scikit-learn, NumPy, pandas.
