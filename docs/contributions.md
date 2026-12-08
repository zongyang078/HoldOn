# Contributions

Every member commits from their own GitHub account, so the commit history shows who wrote what; this page
summarizes it per phase.

| Member | Line | Owns |
| --- | --- | --- |
| Zongyang Li | 2D line | Data (The Way Up loading, Drive distribution), Track 1 baseline and fingertip variant, Kilter recording, labels and hold detection |
| Yen-Wei Lin | Learning line | Evaluation module, Track 2 classifier, ablation, grouped analysis, failure gallery |
| Jinghong Yang | 3D line | Track 3 (WHAM, wall homography, 3D distances), system integration, demo video |

## Phase 3 (final implementation and evaluation, in progress)

- **Zongyang Li:** Kilter recording (15 climbs, 6 climbers, 6 routes) and processing (HDR→SDR, constant
  frame rate, manifest); two-plane board and hold annotation tool; contact labeling tool; 222 contact labels
  on 14 clips; `kilter.zip` packaging and install; documentation restructure; Kilter mode of the 2D pose
  export (RTMW + ViTPose on the 14 climbs); Track 1 cross-dataset test on Kilter (tuned on all of The Way Up,
  applied unchanged); HSV LED hold detection with a held-out evaluation and Track 1 on detected boxes; minimum-duration
  study (why LOPO picks 2 s, Tracks 1 and 3) and the short-contact rule for Track 1 (one hold per limb).
- **Yen-Wei Lin:** 3D distance features for Track 2 (`distance3d` group, read through `holdon.pipeline`);
  Track 2 v2 (SVM on 2D + 3D cues) and v3 (gradient-boosted trees, `holdon.models.boosting`) with the
  version choice made on inner-fold objectives only; ablation runner and table (`holdon.evaluation.ablation`,
  `scripts/run_ablation.py`); grouped analysis of all tracks (`scripts/grouped_analysis.py`); error kinds,
  failure gallery and the 3D check of wrong-hold errors (`holdon.evaluation.failures`,
  `scripts/make_failure_gallery.py`); analysis of Track 2 on occluded Kilter feet; evaluation unit tests;
  learning-line report sections (`docs/final_report_learning_line.md`).
- **Jinghong Yang:** WHAM depth anchoring to the wall; WHAM on all 22 videos (Colab notebook); official
  distance files `wham3d_2026-12-03`; Track 3 LOPO-tuned contact rule with error breakdown; two-plane
  distances and board pose for Kilter; Kilter focal length check (camera distance) and WHAM on the 14 climbs
  (`wham3d-kilter-f1065_2026-12-05`); Track 3 cross-dataset test; system integration (`holdon.pipeline`,
  `scripts/detect_contacts.py`, `scripts/compare_tracks.py`, Track 2 fit / predict split, check that every
  track's events are reproduced exactly); three-track comparison on both datasets (first Kilter run of
  Track 2); multi-track timelines, overlay clips and the demo video; tests for the 3D line, the
  pipeline and the demo tools; Windows fix of the archive layout check.

## Phase 2 (implementation and initial testing)

- **Zongyang Li:** data and Drive distribution; 2D pose export (RTMW, ViTPose++) with climber selection, GCP
  runs and validation; Track 1 baseline and fingertip/toe variant with LOPO tuning; first scoring code (now in
  `holdon.evaluation`); ViTPose comparison; interfaces and documentation; figures, Track 1 demo videos and
  slide material.
- **Yen-Wei Lin:** evaluation module (scoring moved from Track 1 with identical numbers, `evaluate()`,
  hands/feet, route, occlusion and experience breakdowns, `scripts/evaluate.py`); Track 2 v1 (candidate
  limb–hold pairs, 2D overlap + stillness + temporal-context features, Nystroem SVM, LOPO with inner-fold
  tuning, `scripts/run_track2.py`); Track 2 results and figures; Phase 2 progress report draft; presentation
  slides.
- **Jinghong Yang:** WHAM runner on the 2D line's climber keypoints (coverage on `p3_orange` 26% → 96% vs
  WHAM's own tracker); wall pose with one shared focal length and the bolt-hole order fix; 3D limb-to-hold
  distance module and the first distance files (`p3_orange`, `p8_orange`) with the depth-bias diagnosis; WHAM
  Colab set-up.

Phase 2 results and report material: [phase2_results.md](phase2_results.md),
report: [phase2_report.md](phase2_report.md).

## Phase 1 (proposal)

- **Zongyang Li:** GitHub repository and environment; dataset setup (Drive sharing, loader, schema docs);
  dataset and sample slides.
- **Yen-Wei Lin:** evaluation protocol (metrics, leave-one-participant-out splits); related-work review;
  project plan.
- **Jinghong Yang:** problem definition; three-track method design; 3D feasibility study (WHAM, wall
  homography).
