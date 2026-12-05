# Track 3 on Kilter — wham3d-kilter-f1065_2026-12-05, rule (tuned on The Way Up wham3d_2026-12-03, no Kilter tuning)

Macro average over 14 videos; 206 predicted and 222 ground-truth events (18 wall pushes `w`, never predicted, count as FN). Protocol: docs/interfaces.md §5.

## All limbs, hands, feet

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| all | 0.908 / 0.853 / **0.877** | 0.901 / 0.846 / **0.869** | 0.868 / 0.817 / **0.839** | 0.888 |
| hands | 0.949 / 0.908 / **0.924** | 0.940 / 0.900 / **0.915** | 0.932 / 0.892 / **0.907** | 0.921 |
| feet | 0.884 / 0.813 / **0.839** | 0.878 / 0.808 / **0.833** | 0.821 / 0.758 / **0.781** | 0.843 |

## Route (macro over the route's videos)

| Route | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| r1 (3 videos) | 0.964 / 0.878 / **0.918** | 0.927 / 0.845 / **0.884** | 0.891 / 0.813 / **0.850** | 0.903 |
| r2 (2 videos) | 0.929 / 0.817 / **0.866** | 0.929 / 0.817 / **0.866** | 0.929 / 0.817 / **0.866** | 0.935 |
| r3 (5 videos) | 0.887 / 0.919 / **0.902** | 0.887 / 0.919 / **0.902** | 0.854 / 0.885 / **0.868** | 0.873 |
| r4 (1 videos) | 0.882 / 0.750 / **0.811** | 0.882 / 0.750 / **0.811** | 0.765 / 0.650 / **0.703** | 0.902 |
| r5 (1 videos) | 0.818 / 0.818 / **0.818** | 0.818 / 0.818 / **0.818** | 0.818 / 0.818 / **0.818** | 0.836 |
| r6 (2 videos) | 0.915 / 0.754 / **0.823** | 0.915 / 0.754 / **0.823** | 0.886 / 0.734 / **0.798** | 0.890 |

## Occluded vs visible contact frames (frame recall, pooled over all events)

| Limbs | occluded frames | recall occluded | visible frames | recall visible |
| --- | --- | --- | --- | --- |
| all | 3629 | 0.926 | 23759 | 0.922 |
| hands | 2798 | 0.980 | 12390 | 0.972 |
| feet | 831 | 0.745 | 11369 | 0.868 |

## Config (tuned on all 22 The Way Up videos)

| distance_threshold_m | min_duration_s | merge_gap_frames | smoothing_frames |
| --- | --- | --- | --- |
| 0.11 | 2.0 | 60 | 1 |

Same config on The Way Up (in-sample, for reference; the LOPO numbers are in `track3/wham3d_2026-12-03_rule`):

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| The Way Up, all | 0.855 / 0.833 / **0.840** | 0.831 / 0.809 / **0.816** | 0.758 / 0.735 / **0.743** | 0.837 |
