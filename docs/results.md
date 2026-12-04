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
| 3 — 3D distance rule (WHAM, depth-anchored) | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | [track3 rule](../results/tables/track3_wham3d_2026-12-03_rule.md), [errors](../results/tables/track3_wham3d_2026-12-03_rule_errors.md) |

Hands / feet F1 at tIoU > 0:

| Track | hands | feet |
| --- | --- | --- |
| 1 fingertip/toe | 0.828 | 0.908 |
| 1 wrist/ankle | 0.847 | 0.652 |
| 1 ViTPose wrist/ankle | 0.872 | 0.715 |
| 2 v1 | 0.899 | 0.931 |
| 3 | 0.799 | 0.866 |

Main findings so far:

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
Figures: `results/figures/`. Phase 2 write-up (frozen): [phase2_results.md](phase2_results.md).

## Kilter — cross-dataset test

Pending: parameters and models tuned on The Way Up applied unchanged to the 14 Kilter climbs
(222 labelled contacts, [dataset_schema.md](dataset_schema.md) "Kilter").

| Track | tIoU > 0 | tIoU ≥ 0.3 | tIoU ≥ 0.5 |
| --- | --- | --- | --- |
| 1 | — | — | — |
| 2 | — | — | — |
| 3 | — | — | — |
