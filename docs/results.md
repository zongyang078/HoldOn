# Results

Current numbers of every track, one place. Protocol: [interfaces.md §5](interfaces.md)
(macro average over the 22 The Way Up videos, held-out leave-one-participant-out predictions only,
939 labelled contacts including 31 wall pushes `w` that no track predicts). Each row links the full
table in `results/tables/` (hands / feet, route, occlusion and experience breakdowns, chosen parameters).
How to rerun: [reproducing.md](reproducing.md).

## The Way Up — three tracks

P / R / **F1**:

| Track (run) | tIoU > 0 | tIoU ≥ 0.3 | tIoU ≥ 0.5 | Table |
| --- | --- | --- | --- | --- |
| 1 — 2D rule, RTMW fingertip/toe | 0.890 / 0.848 / **0.864** | 0.869 / 0.827 / **0.844** | 0.814 / 0.773 / **0.790** | [track1 fingertip_toe](../results/tables/track1_rtmw-x-384_2026-11-18_fingertip_toe.md) |
| 1 — 2D rule, RTMW wrist/ankle | 0.757 / 0.755 / **0.752** | 0.737 / 0.734 / **0.731** | 0.654 / 0.649 / **0.648** | [track1 wrist_ankle](../results/tables/track1_rtmw-x-384_2026-11-18_wrist_ankle.md) |
| 1 — 2D rule, ViTPose++-H wrist/ankle (paper setting) | 0.799 / 0.796 / **0.795** | 0.774 / 0.771 / **0.770** | 0.711 / 0.706 / **0.706** | [track1 vitpose](../results/tables/track1_vitpose-plus-huge_2026-11-18_wrist_ankle.md) |
| 2 v1 — SVM on 2D overlap + stillness | 0.947 / 0.887 / **0.915** | 0.928 / 0.869 / **0.896** | 0.883 / 0.828 / **0.853** | [track2 v1](../results/tables/track2_rtmw-x-384_2026-11-18_v1.md) |
| 2 v2 — SVM on 2D + 3D cues | 0.948 / 0.878 / **0.910** | 0.925 / 0.857 / **0.888** | 0.882 / 0.816 / **0.846** | [track2 v2](../results/tables/track2_rtmw-x-384_2026-11-18_v2.md) |
| 2 v3 — boosted trees on 2D + 3D cues | 0.957 / 0.882 / **0.917** | 0.941 / 0.867 / **0.901** | 0.904 / 0.833 / **0.866** | [track2 v3](../results/tables/track2_rtmw-x-384_2026-11-18_v3.md) |
| 3 — 3D distance rule (WHAM, depth-anchored) | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | [track3 rule](../results/tables/track3_wham3d_2026-12-03_rule.md), [errors](../results/tables/track3_wham3d_2026-12-03_rule_errors.md) |

Hands / feet F1 at tIoU > 0:

| Track | hands | feet |
| --- | --- | --- |
| 1 fingertip/toe | 0.828 | 0.908 |
| 1 wrist/ankle | 0.847 | 0.652 |
| 1 ViTPose wrist/ankle | 0.872 | 0.715 |
| 2 v1 | 0.899 | 0.931 |
| 2 v2 | 0.889 | 0.933 |
| 2 v3 | 0.898 | 0.938 |
| 3 | 0.799 | 0.866 |

All three tracks side by side on both datasets, from one script: [track comparison](../results/tables/track_comparison.md)
(`scripts/compare_tracks.py`, `holdon.pipeline`; it reproduces the events of each track's own script exactly).

Main findings so far:

- **Track 2 with 3D cues (Phase 3, [learning-line report](final_report_learning_line.md)):** adding Track 3's
  distances to the SVM (v2) does not help (F1 0.910 vs 0.915). Gradient-boosted trees on the same features
  (v3) score higher than v1 on the training participants' inner folds in all 10 folds (mean 0.903 vs 0.889)
  and reach F1 0.917 / 0.901 / 0.866 held out; hand false contacts on a wrong hold drop from 34 to 23. The
  same trees without 3D are almost as good (0.917 / 0.899 / 0.863, 24 wrong-hold hand FPs): most of the gain
  comes from the model, the 3D cues add a little in every inner fold and help occluded feet (0.670 → 0.732).
- **Ablation:** 2D overlap carries Track 2 (−0.066 F1 without it); temporal context sharpens boundaries
  (−0.016 at tIoU ≥ 0.5); 3D distance alone reaches 0.835, the level of the Track 3 rule
  ([ablation](../results/tables/track2_ablation.md), [v3 ablation](../results/tables/track2_v3_ablation.md)).
- **Grouped analysis of all tracks** (hands / feet, occlusion, route, experience, error kinds):
  [grouped analysis](../results/tables/grouped_analysis.md); Track 2 failure cases:
  [failures](../results/tables/track2_v1_failures.md), `results/figures/track2_v1_failure_gallery.png`.
- **Fewer false hand contacts (the research question):** Track 2 v1 cuts false hand contacts at tIoU > 0
  from 91 (Track 1 fingertips) to 38 while finding more correct ones (422 vs 401 of 481).
- **Toes fix the feet in Track 1:** foot F1 0.652 (ankle) → 0.908 (toes); for hands the wrist is better.
- **Track 3** is below Track 1 overall but recalls more occluded hand frames (0.820 vs 0.779) and makes only
  10 predictions while the limb touches nothing; most of its errors pick a neighbouring hold, mainly on the
  denser orange route (F1 0.800 vs 0.863 on green).
- **Minimum duration:** the LOPO folds pick 2.0 s for Track 1 and Track 3 and 1.0 s for Track 2, so contacts
  shorter than that are missed (Track 1: 137 of 939).
- **Paper:** The Way Up reports ~86.6% / ~69% *accuracy* (tIoU > 0 / > 0.5) for its ViTPose baseline; our
  closest setting reaches F1 0.795 / 0.706. Different metrics: context only, not a like-for-like comparison.

Supporting analyses: [Track 3 depth anchoring](../results/tables/track3_depth_anchor.md),
[Track 3 wall pose](../results/tables/track3_wall_pose.md),
[Track 2 candidate coverage](../results/tables/track2_rtmw-x-384_2026-11-18_v1_candidates.md),
[Track 1 breakdowns](../results/tables/track1_rtmw-x-384_2026-11-18_fingertip_toe_breakdowns.md).
Figures: `results/figures/` (all tracks against the labels over a whole video: `timeline_p5_orange.png`,
`timeline_p6_orange.png`, `timeline_k09_c5_r3.png`, from `scripts/make_demo.py`). Phase 2 write-up (frozen): [phase2_results.md](phase2_results.md).

## Kilter — cross-dataset test

14 Kilter climbs (6 climbers, 6 routes, 222 labelled contacts incl. 18 wall pushes `w`, so recall cannot
exceed ~0.92; [dataset_schema.md](dataset_schema.md) "Kilter"). Nothing is tuned on Kilter: Track 1 uses
the config that the LOPO grid picks on **all** 22 The Way Up videos (`scripts/kilter_track1.py`), with the
Kilter pose files `rtmw-x-384-kilter_2026-12-04` (RTMW) and `vitpose-plus-huge-kilter_2026-12-04` (ViTPose).
Track 3 does the same with its rule (`scripts/run_track3.py --kilter-version`) on the WHAM distance files
`wham3d-kilter-f1065_2026-12-05` (two board planes, iPhone focal length 1065 px).

P / R / **F1**, macro over the 14 climbs:

| Track (run) | tIoU > 0 | tIoU ≥ 0.3 | tIoU ≥ 0.5 | Table |
| --- | --- | --- | --- | --- |
| 1 — RTMW fingertip/toe | 0.941 / 0.838 / **0.883** | 0.929 / 0.826 / **0.871** | 0.919 / 0.814 / **0.860** | [track1 kilter fingertip_toe](../results/tables/track1_rtmw-x-384-kilter_2026-12-04_fingertip_toe.md) |
| 1 — RTMW wrist/ankle | 0.900 / 0.826 / **0.856** | 0.892 / 0.818 / **0.847** | 0.874 / 0.798 / **0.829** | [track1 kilter wrist_ankle](../results/tables/track1_rtmw-x-384-kilter_2026-12-04_wrist_ankle.md) |
| 1 — ViTPose++-H wrist/ankle (paper setting) | 0.935 / 0.831 / **0.877** | 0.935 / 0.831 / **0.877** | 0.919 / 0.816 / **0.862** | [track1 kilter vitpose](../results/tables/track1_vitpose-plus-huge-kilter_2026-12-04_wrist_ankle.md) |
| 1 — fingertip/toe on **detected** hold boxes | 0.875 / 0.645 / **0.740** | 0.856 / 0.629 / **0.723** | 0.833 / 0.607 / **0.700** | same table |
| 2 v1 — SVM on 2D cues | 0.970 / 0.870 / **0.915** | 0.970 / 0.870 / **0.915** | 0.934 / 0.839 / **0.882** | [track comparison](../results/tables/track_comparison.md) |
| 2 v2 — SVM on 2D + 3D cues | 0.955 / 0.881 / **0.914** | 0.955 / 0.881 / **0.914** | 0.934 / 0.863 / **0.895** | [track2 kilter](../results/tables/track2_kilter.md) |
| 2 v3 — boosted trees on 2D + 3D cues | 0.978 / 0.874 / **0.920** | 0.978 / 0.874 / **0.920** | 0.951 / 0.849 / **0.895** | [track2 kilter](../results/tables/track2_kilter.md) |
| 3 — 3D distance rule | 0.908 / 0.853 / **0.877** | 0.901 / 0.846 / **0.869** | 0.868 / 0.817 / **0.839** | [track3 kilter](../results/tables/track3_wham3d-kilter-f1065_2026-12-05_rule.md), [errors](../results/tables/track3_wham3d-kilter-f1065_2026-12-05_rule_errors.md) |

Hands / feet F1 at tIoU > 0 (The Way Up in brackets):

| Run | hands | feet |
| --- | --- | --- |
| fingertip/toe | 0.900 (0.828) | 0.878 (0.908) |
| wrist/ankle | 0.912 (0.847) | 0.811 (0.652) |
| ViTPose wrist/ankle | 0.931 (0.872) | 0.828 (0.715) |
| fingertip/toe, detected holds | 0.863 | 0.540 |
| Track 2 v1 | 0.958 (0.899) | 0.874 (0.931) |
| Track 2 v2 | 0.963 (0.889) | 0.864 (0.933) |
| Track 2 v3 | 0.963 (0.898) | 0.880 (0.938) |
| Track 3 rule | 0.924 (0.799) | 0.839 (0.866) |

Findings:

- **Track 1 transfers without retuning:** F1 0.883 on Kilter vs 0.864 on The Way Up (fingertip/toe; every
  pose variant holds or gains). This shows no loss on new data, not better generalization: Kilter
  is easier in some ways (easy routes, one climber, larger holds in pixels) and harder in others (new board,
  camera, resolution, beginners). The pattern of The Way Up holds: wrists are better for hands, toes for feet.
- **Pixel threshold:** Kilter holds and climbers are ~1.9× larger in pixels (1080×1920, closer camera).
  Scaling `distance_px` by the climber-height ratio (20 → 38 px, computed from pose boxes, not labels) does
  not help (F1 0.870 vs 0.883), so the unchanged config is reported.
- **Occlusion:** frame recall 0.741 on occluded vs 0.936 on visible contact frames (hands 0.711 vs 0.965).
- **Track 3 transfers too** (F1 0.877 vs 0.831 LOPO on The Way Up) and closes most of its gap to Track 1
  (0.883). Its 3D distances do not drop when the hand is hidden: occluded hand frames are recalled at 0.980
  (visible 0.972), against 0.711 for Track 1. Feet stay weaker (0.839; occluded foot frames 0.745), and
  19 of its 29 false positives at tIoU ≥ 0.5 pick a neighbouring hold, none fires on an empty limb.
- **Track 2 v1 transfers best** (first Kilter run, through `holdon.pipeline`: SVM trained on all 22 The Way Up
  videos, decoding tuned there, Kilter RTMW pose): F1 0.915 / 0.915 / 0.882, hands 0.958 with 1 false hand
  contact (Track 1: 7, Track 3: 5). Its weak spot is occluded feet (frame recall 0.521 vs 0.844 for Track 1):
  every such contact is found, but it starts late, when the foot becomes visible
  ([known issues](known_issues.md)). v2 and v3 transfer as well (F1 0.914 and 0.920 at tIoU > 0, 0.895 at
  tIoU ≥ 0.5 for both, hands 0.963).
- **Track 3 focal length:** the clips were filmed at 0.8× zoom (1065 px). A first run with the 1× camera's
  1450 px gave F1 0.871 / 0.864 / 0.844, within ±0.006, so the result does not hinge on the exact value.
- **Without manual hold boxes:** with the HSV-detected boxes hands stay close (F1 0.863 vs 0.900) while
  feet drop to 0.540, because half of the pale yellow foot LEDs are not detected (below).

### Kilter hold detection (HSV LED colour)

`scripts/detect_kilter_holds.py`, thresholds set on routes r1 and r3 only
([table](../results/tables/kilter_hold_detection.md), [figure](../results/figures/kilter_hold_detection_r4.jpg)).
Held-out routes r2, r4–r6: precision 0.95, recall 0.76, every matched box has the right role, mean IoU 0.60
(the detection covers the lit LED ring, the manual box the whole hold). Per role recall: start 0.88, any 1.00,
finish 0.67, foot 0.50. One choice was made after seeing all six routes: a smaller closing kernel for
the hand colours (11 px instead of 15 px), motivated by two adjacent start holds merging on the dev route r3.
