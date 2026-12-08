# Three-track comparison

Made by `scripts/compare_tracks.py` (`holdon.pipeline`). Macro average over the videos; matching and metrics as in docs/interfaces.md §5 (wall pushes `w` are never predicted and count as FN). Configs: `configs/pipeline.yaml`.

Recall ceilings: the 2 s minimum duration of Tracks 1 and 3 leaves out 137 of the 939 The Way Up contacts (34 of 222 on Kilter); Track 2's 1 s leaves out 40 of 939 (15 of 222); wall pushes are never predicted (docs/final_report.md §3).

## The Way Up — 22 videos, leave-one-participant-out

Inputs: pose `rtmw-x-384_2026-11-18` (Tracks 1, 2), distances `wham3d_2026-12-03` (Track 3); 939 labelled contacts.

| Track | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| Track 1 - 2D rule | 0.890 / 0.848 / **0.864** | 0.869 / 0.827 / **0.844** | 0.814 / 0.773 / **0.790** | 0.836 |
| Track 1 - 2D rule, hands | 0.834 / 0.832 / **0.828** | 0.799 / 0.796 / **0.792** | 0.726 / 0.721 / **0.719** | 0.835 |
| Track 1 - 2D rule, feet | 0.959 / 0.868 / **0.908** | 0.956 / 0.865 / **0.905** | 0.923 / 0.835 / **0.874** | 0.837 |
| Track 2 - SVM on 2D cues | 0.947 / 0.887 / **0.915** | 0.928 / 0.869 / **0.896** | 0.883 / 0.828 / **0.853** | 0.882 |
| Track 2 - SVM on 2D cues, hands | 0.923 / 0.883 / **0.899** | 0.891 / 0.854 / **0.869** | 0.829 / 0.796 / **0.809** | 0.864 |
| Track 2 - SVM on 2D cues, feet | 0.973 / 0.895 / **0.931** | 0.967 / 0.890 / **0.925** | 0.945 / 0.870 / **0.904** | 0.900 |
| Track 3 - 3D distance rule | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | 0.831 |
| Track 3 - 3D distance rule, hands | 0.804 / 0.804 / **0.799** | 0.767 / 0.766 / **0.762** | 0.679 / 0.678 / **0.675** | 0.838 |
| Track 3 - 3D distance rule, feet | 0.905 / 0.841 / **0.866** | 0.896 / 0.833 / **0.858** | 0.831 / 0.767 / **0.793** | 0.825 |

Hand contacts at tIoU >0 (pooled over videos) and occluded / visible contact frame recall:

| Track | false hand contacts | correct hand contacts | occluded hand frames | visible hand frames | occluded foot frames |
| --- | --- | --- | --- | --- | --- |
| Track 1 - 2D rule | 91 | 401 of 481 | 0.779 | 0.869 | 0.845 |
| Track 2 - SVM on 2D cues | 38 | 422 of 481 | 0.872 | 0.885 | 0.734 |
| Track 3 - 3D distance rule | 102 | 387 of 481 | 0.820 | 0.864 | 0.915 |

## Kilter — 14 climbs, fitted on all of The Way Up, nothing retuned

Inputs: pose `rtmw-x-384-kilter_2026-12-04` (Tracks 1, 2), distances `wham3d-kilter-f1065_2026-12-05` (Track 3); 222 labelled contacts.

| Track | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| Track 1 - 2D rule | 0.941 / 0.838 / **0.883** | 0.929 / 0.826 / **0.871** | 0.919 / 0.814 / **0.860** | 0.890 |
| Track 1 - 2D rule, hands | 0.934 / 0.881 / **0.900** | 0.913 / 0.854 / **0.876** | 0.895 / 0.829 / **0.856** | 0.918 |
| Track 1 - 2D rule, feet | 0.956 / 0.824 / **0.878** | 0.956 / 0.824 / **0.878** | 0.956 / 0.824 / **0.878** | 0.857 |
| Track 2 - SVM on 2D cues | 0.970 / 0.870 / **0.915** | 0.970 / 0.870 / **0.915** | 0.934 / 0.839 / **0.882** | 0.900 |
| Track 2 - SVM on 2D cues, hands | 0.986 / 0.934 / **0.958** | 0.986 / 0.934 / **0.958** | 0.961 / 0.909 / **0.933** | 0.912 |
| Track 2 - SVM on 2D cues, feet | 0.959 / 0.816 / **0.874** | 0.959 / 0.816 / **0.874** | 0.901 / 0.780 / **0.830** | 0.884 |
| Track 3 - 3D distance rule | 0.908 / 0.853 / **0.877** | 0.901 / 0.846 / **0.869** | 0.868 / 0.817 / **0.839** | 0.888 |
| Track 3 - 3D distance rule, hands | 0.949 / 0.908 / **0.924** | 0.940 / 0.900 / **0.915** | 0.932 / 0.892 / **0.907** | 0.921 |
| Track 3 - 3D distance rule, feet | 0.884 / 0.813 / **0.839** | 0.878 / 0.808 / **0.833** | 0.821 / 0.758 / **0.781** | 0.843 |

Hand contacts at tIoU >0 (pooled over videos) and occluded / visible contact frame recall:

| Track | false hand contacts | correct hand contacts | occluded hand frames | visible hand frames | occluded foot frames |
| --- | --- | --- | --- | --- | --- |
| Track 1 - 2D rule | 7 | 102 of 115 | 0.711 | 0.965 | 0.844 |
| Track 2 - SVM on 2D cues | 1 | 108 of 115 | 0.812 | 0.941 | 0.521 |
| Track 3 - 3D distance rule | 5 | 105 of 115 | 0.980 | 0.972 | 0.745 |
