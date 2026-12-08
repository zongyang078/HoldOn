# Track 2 v2 and v3 on Kilter (cross-dataset test)

Made by `scripts/compare_tracks.py --tracks 2 --datasets kilter` with a pipeline config whose track 2 points to `configs/track2_v2.yaml` or `configs/track2_v3.yaml` (`configs/pipeline.yaml` otherwise unchanged). Fitted on all 22 The Way Up videos, decoding tuned there, nothing retuned on Kilter. Track 1, Track 3 and Track 2 v1: [track comparison](track_comparison.md).

### Track 2 v2 (SVM on 2D + 3D cues)

Inputs: pose `rtmw-x-384-kilter_2026-12-04` (Tracks 1, 2), distances `wham3d-kilter-f1065_2026-12-05` (Track 3); 222 labelled contacts.

| Track | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| Track 2 v2 - SVM on 2D + 3D cues | 0.955 / 0.881 / **0.914** | 0.955 / 0.881 / **0.914** | 0.934 / 0.863 / **0.895** | 0.916 |
| Track 2 v2 - SVM on 2D + 3D cues, hands | 0.982 / 0.948 / **0.963** | 0.982 / 0.948 / **0.963** | 0.974 / 0.941 / **0.956** | 0.937 |
| Track 2 v2 - SVM on 2D + 3D cues, feet | 0.930 / 0.818 / **0.864** | 0.930 / 0.818 / **0.864** | 0.891 / 0.791 / **0.832** | 0.887 |

Hand contacts at tIoU >0 (pooled over videos) and occluded / visible contact frame recall:

| Track | false hand contacts | correct hand contacts | occluded hand frames | visible hand frames | occluded foot frames |
| --- | --- | --- | --- | --- | --- |
| Track 2 v2 - SVM on 2D + 3D cues | 2 | 109 of 115 | 0.935 | 0.963 | 0.721 |

### Track 2 v3 (boosted trees on 2D + 3D cues)

Inputs: pose `rtmw-x-384-kilter_2026-12-04` (Tracks 1, 2), distances `wham3d-kilter-f1065_2026-12-05` (Track 3); 222 labelled contacts.

| Track | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| Track 2 v3 - boosted trees on 2D + 3D cues | 0.978 / 0.874 / **0.920** | 0.978 / 0.874 / **0.920** | 0.951 / 0.849 / **0.895** | 0.889 |
| Track 2 v3 - boosted trees on 2D + 3D cues, hands | 0.986 / 0.943 / **0.963** | 0.986 / 0.943 / **0.963** | 0.970 / 0.927 / **0.947** | 0.911 |
| Track 2 v3 - boosted trees on 2D + 3D cues, feet | 0.973 / 0.818 / **0.880** | 0.973 / 0.818 / **0.880** | 0.929 / 0.781 / **0.840** | 0.858 |

Hand contacts at tIoU >0 (pooled over videos) and occluded / visible contact frame recall:

| Track | false hand contacts | correct hand contacts | occluded hand frames | visible hand frames | occluded foot frames |
| --- | --- | --- | --- | --- | --- |
| Track 2 v3 - boosted trees on 2D + 3D cues | 1 | 109 of 115 | 0.904 | 0.934 | 0.461 |
