# Track 3 — wham3d_2026-12-03, rule (3D distance rule, LOPO)

Macro average over 22 videos; 913 predicted and 939 ground-truth events (31 wall pushes `w`, never predicted, count as FN). Protocol: docs/evaluation_protocol.md.

## All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | 0.831 |
| hands | 0.804 / 0.804 / **0.799** | 0.767 / 0.766 / **0.762** | 0.679 / 0.678 / **0.675** | 0.838 |
| feet | 0.905 / 0.841 / **0.866** | 0.896 / 0.833 / **0.858** | 0.831 / 0.767 / **0.793** | 0.825 |

## Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| green (11 videos) | 0.913 / 0.822 / **0.863** | 0.897 / 0.807 / **0.848** | 0.812 / 0.730 / **0.767** | 0.843 |
| orange (11 videos) | 0.786 / 0.820 / **0.800** | 0.755 / 0.786 / **0.767** | 0.682 / 0.708 / **0.692** | 0.818 |

## Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 35303 | 0.823 | 89491 | 0.864 |
| hands | 34313 | 0.820 | 33015 | 0.864 |
| feet | 990 | 0.915 | 56476 | 0.864 |

## Climber experience (group averages only; macro over the group's videos)

| Climbing for | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| less than 1 year + 1-2 years (6 participants, 12 videos) | 0.834 / 0.825 / **0.827** | 0.804 / 0.792 / **0.795** | 0.729 / 0.718 / **0.721** | 0.838 |
| 5-10 years (2 participants, 4 videos) | 0.886 / 0.844 / **0.862** | 0.880 / 0.839 / **0.856** | 0.817 / 0.779 / **0.795** | 0.843 |
| more than 10 years (2 participants, 6 videos) | 0.856 / 0.797 / **0.820** | 0.835 / 0.777 / **0.800** | 0.736 / 0.682 / **0.703** | 0.807 |

## Untuned default config (`configs/track3.yaml`, no LOPO)

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.548 / 0.861 / **0.666** | 0.457 / 0.715 / **0.554** | 0.337 / 0.524 / **0.408** | 0.764 |
| hands | 0.488 / 0.850 / **0.615** | 0.392 / 0.679 / **0.493** | 0.273 / 0.464 / **0.341** | 0.743 |
| feet | 0.630 / 0.872 / **0.727** | 0.549 / 0.753 / **0.630** | 0.427 / 0.584 / **0.490** | 0.781 |

## Config chosen per fold (objective mean_f1, 10 folds)

| Held-out participant | distance_threshold_m | min_duration_s | merge_gap_frames | smoothing_frames |
| --- | --- | --- | --- | --- |
| 1 | 0.11 | 2.0 | 60 | 1 |
| 2 | 0.15 | 2.0 | 25 | 1 |
| 3 | 0.11 | 2.0 | 60 | 1 |
| 4 | 0.11 | 2.0 | 60 | 1 |
| 5 | 0.15 | 2.0 | 60 | 9 |
| 6 | 0.11 | 2.0 | 60 | 1 |
| 7 | 0.11 | 2.0 | 60 | 1 |
| 8 | 0.11 | 2.0 | 60 | 1 |
| 9 | 0.11 | 2.0 | 40 | 1 |
| 10 | 0.11 | 2.0 | 60 | 1 |
