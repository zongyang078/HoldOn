# Track 1 on Kilter — vitpose-plus-huge-kilter_2026-12-04, wrist_ankle

Config tuned on all 22 The Way Up videos (vitpose-plus-huge_2026-11-18, objective mean_f1): `distance_px` = 30, `min_duration_s` = 2.0, `merge_gap_frames` = 40, `smoothing.window` = 5, `min_score.vitpose` = 0.05. Applied to 14 Kilter climbs without retuning. *Scaled*: `distance_px` × 1.90 (median climber box height Kilter / The Way Up) = 56.9 px. *Detected holds*: boxes from `scripts/detect_kilter_holds.py` instead of the manual ones (a detection takes the id of the manual box it matches; contacts on unmatched detections are false positives, holds that were not detected cannot be found).

## Unchanged vs scaled pixel threshold, manual vs detected holds

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| unchanged, all | 0.935 / 0.831 / **0.877** | 0.935 / 0.831 / **0.877** | 0.919 / 0.816 / **0.862** | 0.907 |
| unchanged, hands | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.938 |
| unchanged, feet | 0.876 / 0.800 / **0.828** | 0.876 / 0.800 / **0.828** | 0.846 / 0.770 / **0.799** | 0.864 |
| scaled, all | 0.925 / 0.831 / **0.873** | 0.925 / 0.831 / **0.873** | 0.909 / 0.816 / **0.857** | 0.898 |
| scaled, hands | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.934 |
| scaled, feet | 0.858 / 0.800 / **0.821** | 0.858 / 0.800 / **0.821** | 0.829 / 0.770 / **0.792** | 0.850 |
| unchanged, detected holds, all | 0.917 / 0.620 / **0.735** | 0.912 / 0.616 / **0.731** | 0.897 / 0.605 / **0.718** | 0.909 |
| unchanged, detected holds, hands | 0.984 / 0.847 / **0.907** | 0.975 / 0.838 / **0.898** | 0.975 / 0.838 / **0.898** | 0.934 |
| unchanged, detected holds, feet | 0.722 / 0.357 / **0.468** | 0.722 / 0.357 / **0.468** | 0.683 / 0.334 / **0.439** | 0.844 |
| scaled, detected holds, all | 0.873 / 0.664 / **0.751** | 0.869 / 0.661 / **0.747** | 0.855 / 0.649 / **0.735** | 0.900 |
| scaled, detected holds, hands | 0.966 / 0.847 / **0.899** | 0.957 / 0.838 / **0.890** | 0.957 / 0.838 / **0.890** | 0.929 |
| scaled, detected holds, feet | 0.707 / 0.446 / **0.539** | 0.707 / 0.446 / **0.539** | 0.679 / 0.423 / **0.513** | 0.841 |

## Breakdowns, unchanged

Macro average over 14 videos; 198 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.935 / 0.831 / **0.877** | 0.935 / 0.831 / **0.877** | 0.919 / 0.816 / **0.862** | 0.907 |
| hands | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.938 |
| feet | 0.876 / 0.800 / **0.828** | 0.876 / 0.800 / **0.828** | 0.846 / 0.770 / **0.799** | 0.864 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.980 / 0.813 / **0.887** | 0.980 / 0.813 / **0.887** | 0.961 / 0.798 / **0.870** | 0.918 |
| r2 (2 videos) | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 0.950 |
| r3 (5 videos) | 0.895 / 0.897 / **0.895** | 0.895 / 0.897 / **0.895** | 0.872 / 0.873 / **0.872** | 0.904 |
| r4 (1 videos) | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.906 |
| r5 (1 videos) | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 0.882 |
| r6 (2 videos) | 0.869 / 0.775 / **0.819** | 0.869 / 0.775 / **0.819** | 0.844 / 0.754 / **0.796** | 0.887 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.945 | 23759 | 0.896 |
| hands | 2798 | 0.972 | 12390 | 0.969 |
| feet | 831 | 0.856 | 11369 | 0.817 |

## Breakdowns, scaled

Macro average over 14 videos; 201 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.925 / 0.831 / **0.873** | 0.925 / 0.831 / **0.873** | 0.909 / 0.816 / **0.857** | 0.898 |
| hands | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.993 / 0.882 / **0.931** | 0.934 |
| feet | 0.858 / 0.800 / **0.821** | 0.858 / 0.800 / **0.821** | 0.829 / 0.770 / **0.792** | 0.850 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.960 / 0.813 / **0.879** | 0.960 / 0.813 / **0.879** | 0.940 / 0.798 / **0.862** | 0.906 |
| r2 (2 videos) | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 0.946 |
| r3 (5 videos) | 0.885 / 0.897 / **0.891** | 0.885 / 0.897 / **0.891** | 0.862 / 0.873 / **0.867** | 0.892 |
| r4 (1 videos) | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.895 |
| r5 (1 videos) | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 0.886 |
| r6 (2 videos) | 0.849 / 0.775 / **0.810** | 0.849 / 0.775 / **0.810** | 0.825 / 0.754 / **0.788** | 0.886 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.970 | 23759 | 0.900 |
| hands | 2798 | 0.979 | 12390 | 0.969 |
| feet | 831 | 0.941 | 11369 | 0.824 |
