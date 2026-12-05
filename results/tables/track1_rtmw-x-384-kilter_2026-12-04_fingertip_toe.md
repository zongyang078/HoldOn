# Track 1 on Kilter — rtmw-x-384-kilter_2026-12-04, fingertip_toe

Config tuned on all 22 The Way Up videos (rtmw-x-384_2026-11-18, objective mean_f1): `distance_px` = 20, `min_duration_s` = 2.0, `merge_gap_frames` = 40, `smoothing.window` = 9, `min_score.rtmw` = 1.5. Applied to 14 Kilter climbs without retuning. *Scaled*: `distance_px` × 1.90 (median climber box height Kilter / The Way Up) = 38.1 px. *Detected holds*: boxes from `scripts/detect_kilter_holds.py` instead of the manual ones (a detection takes the id of the manual box it matches; contacts on unmatched detections are false positives, holds that were not detected cannot be found).

## Unchanged vs scaled pixel threshold, manual vs detected holds

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| unchanged, all | 0.941 / 0.838 / **0.883** | 0.929 / 0.826 / **0.871** | 0.919 / 0.814 / **0.860** | 0.890 |
| unchanged, hands | 0.934 / 0.881 / **0.900** | 0.913 / 0.854 / **0.876** | 0.895 / 0.829 / **0.856** | 0.918 |
| unchanged, feet | 0.956 / 0.824 / **0.878** | 0.956 / 0.824 / **0.878** | 0.956 / 0.824 / **0.878** | 0.857 |
| scaled, all | 0.906 / 0.845 / **0.870** | 0.896 / 0.832 / **0.858** | 0.887 / 0.820 / **0.848** | 0.885 |
| scaled, hands | 0.910 / 0.889 / **0.889** | 0.892 / 0.863 / **0.868** | 0.878 / 0.838 / **0.850** | 0.917 |
| scaled, feet | 0.905 / 0.824 / **0.859** | 0.905 / 0.824 / **0.859** | 0.905 / 0.824 / **0.859** | 0.846 |
| unchanged, detected holds, all | 0.875 / 0.645 / **0.740** | 0.856 / 0.629 / **0.723** | 0.833 / 0.607 / **0.700** | 0.900 |
| unchanged, detected holds, hands | 0.898 / 0.840 / **0.863** | 0.877 / 0.813 / **0.840** | 0.846 / 0.768 / **0.803** | 0.915 |
| unchanged, detected holds, feet | 0.788 / 0.418 / **0.540** | 0.776 / 0.410 / **0.531** | 0.776 / 0.410 / **0.531** | 0.869 |
| scaled, detected holds, all | 0.862 / 0.667 / **0.750** | 0.858 / 0.663 / **0.746** | 0.847 / 0.654 / **0.737** | 0.893 |
| scaled, detected holds, hands | 0.907 / 0.848 / **0.873** | 0.898 / 0.840 / **0.864** | 0.883 / 0.822 / **0.848** | 0.911 |
| scaled, detected holds, feet | 0.752 / 0.446 / **0.554** | 0.752 / 0.446 / **0.554** | 0.752 / 0.446 / **0.554** | 0.859 |

## Breakdowns, unchanged

Macro average over 14 videos; 197 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.941 / 0.838 / **0.883** | 0.929 / 0.826 / **0.871** | 0.919 / 0.814 / **0.860** | 0.890 |
| hands | 0.934 / 0.881 / **0.900** | 0.913 / 0.854 / **0.876** | 0.895 / 0.829 / **0.856** | 0.918 |
| feet | 0.956 / 0.824 / **0.878** | 0.956 / 0.824 / **0.878** | 0.956 / 0.824 / **0.878** | 0.857 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 1.000 / 0.846 / **0.916** | 0.979 / 0.829 / **0.897** | 0.979 / 0.829 / **0.897** | 0.901 |
| r2 (2 videos) | 0.929 / 0.762 / **0.837** | 0.929 / 0.762 / **0.837** | 0.929 / 0.762 / **0.837** | 0.944 |
| r3 (5 videos) | 0.935 / 0.909 / **0.918** | 0.915 / 0.884 / **0.896** | 0.895 / 0.859 / **0.873** | 0.891 |
| r4 (1 videos) | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.913 |
| r5 (1 videos) | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 1.000 / 0.727 / **0.842** | 0.871 |
| r6 (2 videos) | 0.850 / 0.802 / **0.822** | 0.850 / 0.802 / **0.822** | 0.825 / 0.781 / **0.800** | 0.849 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.741 | 23759 | 0.936 |
| hands | 2798 | 0.711 | 12390 | 0.965 |
| feet | 831 | 0.844 | 11369 | 0.905 |

## Breakdowns, scaled

Macro average over 14 videos; 207 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.906 / 0.845 / **0.870** | 0.896 / 0.832 / **0.858** | 0.887 / 0.820 / **0.848** | 0.885 |
| hands | 0.910 / 0.889 / **0.889** | 0.892 / 0.863 / **0.868** | 0.878 / 0.838 / **0.850** | 0.917 |
| feet | 0.905 / 0.824 / **0.859** | 0.905 / 0.824 / **0.859** | 0.905 / 0.824 / **0.859** | 0.846 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.980 / 0.846 / **0.908** | 0.961 / 0.829 / **0.890** | 0.961 / 0.829 / **0.890** | 0.894 |
| r2 (2 videos) | 0.929 / 0.762 / **0.837** | 0.929 / 0.762 / **0.837** | 0.929 / 0.762 / **0.837** | 0.938 |
| r3 (5 videos) | 0.898 / 0.909 / **0.895** | 0.881 / 0.884 / **0.875** | 0.865 / 0.859 / **0.855** | 0.883 |
| r4 (1 videos) | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.941 / 0.800 / **0.865** | 0.908 |
| r5 (1 videos) | 0.900 / 0.818 / **0.857** | 0.900 / 0.818 / **0.857** | 0.900 / 0.818 / **0.857** | 0.861 |
| r6 (2 videos) | 0.779 / 0.802 / **0.790** | 0.779 / 0.802 / **0.790** | 0.758 / 0.781 / **0.769** | 0.850 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.780 | 23759 | 0.940 |
| hands | 2798 | 0.734 | 12390 | 0.970 |
| feet | 831 | 0.934 | 11369 | 0.908 |
