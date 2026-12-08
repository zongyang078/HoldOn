# Track 1 on Kilter — rtmw-x-384-kilter_2026-12-04, fingertip_toe + short-contact rule (one hold per limb)

Config tuned on all 22 The Way Up videos (rtmw-x-384_2026-11-18, objective mean_f1): `distance_px` = 10, `min_duration_s` = 2.5, `merge_gap_frames` = 60, `smoothing.window` = 5, `min_score.rtmw` = 0.25, `short_contacts.min_duration_s` = 1.0, `short_contacts.limbs` = all. Applied to 14 Kilter climbs without retuning. *Scaled*: `distance_px` × 1.90 (median climber box height Kilter / The Way Up) = 19.0 px. *Detected holds*: boxes from `scripts/detect_kilter_holds.py` instead of the manual ones (a detection takes the id of the manual box it matches; contacts on unmatched detections are false positives, holds that were not detected cannot be found).

## Unchanged vs scaled pixel threshold, manual vs detected holds

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| unchanged, all | 0.912 / 0.899 / **0.900** | 0.899 / 0.883 / **0.885** | 0.870 / 0.853 / **0.856** | 0.888 |
| unchanged, hands | 0.915 / 0.969 / **0.932** | 0.898 / 0.942 / **0.912** | 0.871 / 0.903 / **0.881** | 0.914 |
| unchanged, feet | 0.934 / 0.832 / **0.872** | 0.927 / 0.826 / **0.865** | 0.899 / 0.807 / **0.843** | 0.855 |
| scaled, all | 0.901 / 0.899 / **0.895** | 0.888 / 0.883 / **0.881** | 0.859 / 0.853 / **0.852** | 0.888 |
| scaled, hands | 0.906 / 0.969 / **0.928** | 0.889 / 0.942 / **0.908** | 0.862 / 0.903 / **0.877** | 0.914 |
| scaled, feet | 0.925 / 0.832 / **0.869** | 0.917 / 0.826 / **0.863** | 0.890 / 0.807 / **0.840** | 0.854 |
| unchanged, detected holds, all | 0.876 / 0.660 / **0.751** | 0.842 / 0.634 / **0.722** | 0.783 / 0.589 / **0.672** | 0.881 |
| unchanged, detected holds, hands | 0.898 / 0.871 / **0.882** | 0.875 / 0.844 / **0.857** | 0.819 / 0.791 / **0.803** | 0.902 |
| unchanged, detected holds, feet | 0.791 / 0.406 / **0.533** | 0.711 / 0.364 / **0.478** | 0.667 / 0.339 / **0.446** | 0.832 |
| scaled, detected holds, all | 0.843 / 0.692 / **0.758** | 0.809 / 0.663 / **0.727** | 0.780 / 0.639 / **0.701** | 0.892 |
| scaled, detected holds, hands | 0.878 / 0.883 / **0.877** | 0.855 / 0.856 / **0.852** | 0.824 / 0.824 / **0.821** | 0.909 |
| scaled, detected holds, feet | 0.740 / 0.454 / **0.560** | 0.693 / 0.424 / **0.524** | 0.670 / 0.410 / **0.506** | 0.857 |

## Breakdowns, unchanged

Macro average over 14 videos; 216 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.912 / 0.899 / **0.900** | 0.899 / 0.883 / **0.885** | 0.870 / 0.853 / **0.856** | 0.888 |
| hands | 0.915 / 0.969 / **0.932** | 0.898 / 0.942 / **0.912** | 0.871 / 0.903 / **0.881** | 0.914 |
| feet | 0.934 / 0.832 / **0.872** | 0.927 / 0.826 / **0.865** | 0.899 / 0.807 / **0.843** | 0.855 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.963 / 0.886 / **0.922** | 0.926 / 0.853 / **0.887** | 0.907 / 0.837 / **0.870** | 0.895 |
| r2 (2 videos) | 0.950 / 1.000 / **0.974** | 0.950 / 1.000 / **0.974** | 0.950 / 1.000 / **0.974** | 0.906 |
| r3 (5 videos) | 0.887 / 0.931 / **0.899** | 0.872 / 0.906 / **0.880** | 0.833 / 0.859 / **0.838** | 0.890 |
| r4 (1 videos) | 1.000 / 0.850 / **0.919** | 1.000 / 0.850 / **0.919** | 0.941 / 0.800 / **0.865** | 0.900 |
| r5 (1 videos) | 1.000 / 0.818 / **0.900** | 1.000 / 0.818 / **0.900** | 1.000 / 0.818 / **0.900** | 0.870 |
| r6 (2 videos) | 0.774 / 0.802 / **0.783** | 0.774 / 0.802 / **0.783** | 0.727 / 0.760 / **0.738** | 0.864 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.761 | 23759 | 0.949 |
| hands | 2798 | 0.780 | 12390 | 0.988 |
| feet | 831 | 0.698 | 11369 | 0.906 |

## Breakdowns, scaled

Macro average over 14 videos; 218 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

### All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.901 / 0.899 / **0.895** | 0.888 / 0.883 / **0.881** | 0.859 / 0.853 / **0.852** | 0.888 |
| hands | 0.906 / 0.969 / **0.928** | 0.889 / 0.942 / **0.908** | 0.862 / 0.903 / **0.877** | 0.914 |
| feet | 0.925 / 0.832 / **0.869** | 0.917 / 0.826 / **0.863** | 0.890 / 0.807 / **0.840** | 0.854 |

### Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.963 / 0.886 / **0.922** | 0.926 / 0.853 / **0.887** | 0.907 / 0.837 / **0.870** | 0.905 |
| r2 (2 videos) | 0.950 / 1.000 / **0.974** | 0.950 / 1.000 / **0.974** | 0.950 / 1.000 / **0.974** | 0.913 |
| r3 (5 videos) | 0.876 / 0.931 / **0.894** | 0.861 / 0.906 / **0.875** | 0.822 / 0.859 / **0.833** | 0.882 |
| r4 (1 videos) | 1.000 / 0.850 / **0.919** | 1.000 / 0.850 / **0.919** | 0.941 / 0.800 / **0.865** | 0.905 |
| r5 (1 videos) | 0.900 / 0.818 / **0.857** | 0.900 / 0.818 / **0.857** | 0.900 / 0.818 / **0.857** | 0.853 |
| r6 (2 videos) | 0.773 / 0.802 / **0.784** | 0.773 / 0.802 / **0.784** | 0.727 / 0.760 / **0.741** | 0.862 |

### Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.809 | 23759 | 0.953 |
| hands | 2798 | 0.791 | 12390 | 0.990 |
| feet | 831 | 0.870 | 11369 | 0.912 |
