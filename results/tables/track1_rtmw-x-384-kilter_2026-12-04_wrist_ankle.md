# Track 1 on Kilter — rtmw-x-384-kilter_2026-12-04, wrist_ankle

Config tuned on all 22 The Way Up videos (rtmw-x-384_2026-11-18, objective mean_f1): `distance_px` = 45, `min_duration_s` = 2.0, `merge_gap_frames` = 25, `smoothing.window` = 9, `min_score.rtmw` = 0.25. Applied to 14 Kilter climbs without retuning. *Scaled*: `distance_px` × 1.90 (median climber box height Kilter / The Way Up) = 85.7 px. *Detected holds*: boxes from `scripts/detect_kilter_holds.py` instead of the manual ones (a detection takes the id of the manual box it matches; contacts on unmatched detections are false positives, holds that were not detected cannot be found).

## Unchanged vs scaled pixel threshold, manual vs detected holds

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| unchanged, all | 0.900 / 0.826 / **0.856** | 0.892 / 0.818 / **0.847** | 0.874 / 0.798 / **0.829** | 0.895 |
| unchanged, hands | 0.957 / 0.891 / **0.912** | 0.957 / 0.891 / **0.912** | 0.948 / 0.873 / **0.900** | 0.925 |
| unchanged, feet | 0.855 / 0.782 / **0.811** | 0.840 / 0.765 / **0.795** | 0.819 / 0.745 / **0.775** | 0.852 |
| scaled, all | 0.899 / 0.831 / **0.857** | 0.887 / 0.819 / **0.846** | 0.865 / 0.794 / **0.823** | 0.889 |
| scaled, hands | 0.957 / 0.891 / **0.912** | 0.957 / 0.891 / **0.912** | 0.948 / 0.873 / **0.900** | 0.922 |
| scaled, feet | 0.855 / 0.790 / **0.815** | 0.835 / 0.767 / **0.794** | 0.804 / 0.737 / **0.763** | 0.841 |
| unchanged, detected holds, all | 0.872 / 0.641 / **0.736** | 0.872 / 0.641 / **0.736** | 0.846 / 0.621 / **0.713** | 0.905 |
| unchanged, detected holds, hands | 0.954 / 0.838 / **0.889** | 0.954 / 0.838 / **0.889** | 0.936 / 0.820 / **0.871** | 0.926 |
| unchanged, detected holds, feet | 0.689 / 0.406 / **0.504** | 0.689 / 0.406 / **0.504** | 0.654 / 0.386 / **0.479** | 0.856 |
| scaled, detected holds, all | 0.771 / 0.657 / **0.704** | 0.763 / 0.648 / **0.695** | 0.751 / 0.637 / **0.684** | 0.894 |
| scaled, detected holds, hands | 0.921 / 0.838 / **0.872** | 0.921 / 0.838 / **0.872** | 0.921 / 0.838 / **0.872** | 0.923 |
| scaled, detected holds, feet | 0.553 / 0.439 / **0.478** | 0.536 / 0.420 / **0.460** | 0.513 / 0.400 / **0.439** | 0.830 |

## Breakdowns, unchanged

Macro average over 14 videos; 204 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.900 / 0.826 / **0.856** | 0.892 / 0.818 / **0.847** | 0.874 / 0.798 / **0.829** | 0.895 |
| hands | 0.957 / 0.891 / **0.912** | 0.957 / 0.891 / **0.912** | 0.948 / 0.873 / **0.900** | 0.925 |
| feet | 0.855 / 0.782 / **0.811** | 0.840 / 0.765 / **0.795** | 0.819 / 0.745 / **0.775** | 0.852 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.961 / 0.829 / **0.889** | 0.961 / 0.829 / **0.889** | 0.942 / 0.813 / **0.872** | 0.907 |
| r2 (2 videos) | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 0.924 |
| r3 (5 videos) | 0.805 / 0.874 / **0.832** | 0.782 / 0.849 / **0.809** | 0.753 / 0.812 / **0.776** | 0.885 |
| r4 (1 videos) | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.897 |
| r5 (1 videos) | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 0.917 |
| r6 (2 videos) | 0.875 / 0.775 / **0.822** | 0.875 / 0.775 / **0.822** | 0.852 / 0.754 / **0.800** | 0.879 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.927 | 23759 | 0.873 |
| hands | 2798 | 0.930 | 12390 | 0.967 |
| feet | 831 | 0.918 | 11369 | 0.770 |

## Breakdowns, scaled

Macro average over 14 videos; 206 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.899 / 0.831 / **0.857** | 0.887 / 0.819 / **0.846** | 0.865 / 0.794 / **0.823** | 0.889 |
| hands | 0.957 / 0.891 / **0.912** | 0.957 / 0.891 / **0.912** | 0.948 / 0.873 / **0.900** | 0.922 |
| feet | 0.855 / 0.790 / **0.815** | 0.835 / 0.767 / **0.794** | 0.804 / 0.737 / **0.763** | 0.841 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.961 / 0.829 / **0.889** | 0.961 / 0.829 / **0.889** | 0.942 / 0.813 / **0.872** | 0.899 |
| r2 (2 videos) | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 1.000 / 0.817 / **0.899** | 0.921 |
| r3 (5 videos) | 0.808 / 0.885 / **0.840** | 0.786 / 0.861 / **0.816** | 0.735 / 0.801 / **0.762** | 0.882 |
| r4 (1 videos) | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.891 |
| r5 (1 videos) | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 0.915 |
| r6 (2 videos) | 0.857 / 0.775 / **0.814** | 0.834 / 0.754 / **0.792** | 0.834 / 0.754 / **0.792** | 0.864 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.931 | 23759 | 0.874 |
| hands | 2798 | 0.930 | 12390 | 0.967 |
| feet | 831 | 0.931 | 11369 | 0.772 |
