# Grouped analysis — The Way Up, all tracks

Made by `scripts/grouped_analysis.py` from each track's held-out LOPO events (Track 1: `results/pipeline/wayup/track1_events.csv`, Track 2 v1: `results/track2/rtmw-x-384_2026-11-18_v1/events_lopo.csv`, Track 2 v2: `results/track2/rtmw-x-384_2026-11-18_v2/events_lopo.csv`, Track 2 v3: `results/track2/rtmw-x-384_2026-11-18_v3/events_lopo.csv`, Track 3: `results/pipeline/wayup/track3_events.csv`). F1 is the macro average over the group's videos; frame recall and error counts are pooled. Experience groups merge answers until each group has at least 2 participants; only group averages are reported.

## 1. Hands vs feet (F1)

| Track | hands @>0 | hands @≥0.3 | hands @≥0.5 | feet @>0 | feet @≥0.3 | feet @≥0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| Track 1 | 0.828 | 0.792 | 0.719 | 0.908 | 0.905 | 0.874 |
| Track 2 v1 | 0.899 | 0.869 | 0.809 | 0.931 | 0.925 | 0.904 |
| Track 2 v2 | 0.889 | 0.859 | 0.803 | 0.933 | 0.920 | 0.894 |
| Track 2 v3 | 0.898 | 0.878 | 0.829 | 0.938 | 0.928 | 0.907 |
| Track 3 | 0.799 | 0.762 | 0.675 | 0.866 | 0.858 | 0.793 |

## 2. Occluded vs visible contact frames (frame recall)

| Track | hands occluded | hands visible | gap | feet occluded | feet visible |
| --- | --- | --- | --- | --- | --- |
| Track 1 | 0.779 | 0.869 | -0.090 | 0.845 | 0.925 |
| Track 2 v1 | 0.872 | 0.885 | -0.013 | 0.734 | 0.919 |
| Track 2 v2 | 0.852 | 0.897 | -0.045 | 0.732 | 0.900 |
| Track 2 v3 | 0.862 | 0.896 | -0.034 | 0.732 | 0.910 |
| Track 3 | 0.820 | 0.864 | -0.044 | 0.915 | 0.864 |

Frames: hands 34313 occluded / 33015 visible; feet 990 occluded / 56476 visible.

## 3. Route (F1)

| Track | green @>0 | green @≥0.3 | green @≥0.5 | orange @>0 | orange @≥0.3 | orange @≥0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| Track 1 | 0.884 | 0.867 | 0.814 | 0.845 | 0.821 | 0.765 |
| Track 2 v1 | 0.908 | 0.899 | 0.849 | 0.922 | 0.893 | 0.856 |
| Track 2 v2 | 0.906 | 0.884 | 0.849 | 0.914 | 0.891 | 0.843 |
| Track 2 v3 | 0.910 | 0.899 | 0.861 | 0.923 | 0.904 | 0.871 |
| Track 3 | 0.863 | 0.848 | 0.767 | 0.800 | 0.767 | 0.692 |

## 4. Climbing experience (F1 @>0)

| Track | less than 1 year + 1-2 years (6 participants, 12 videos) | 5-10 years (2 participants, 4 videos) | more than 10 years (2 participants, 6 videos) |
| --- | --- | --- | --- |
| Track 1 | 0.864 | 0.885 | 0.851 |
| Track 2 v1 | 0.912 | 0.924 | 0.914 |
| Track 2 v2 | 0.906 | 0.922 | 0.911 |
| Track 2 v3 | 0.913 | 0.925 | 0.918 |
| Track 3 | 0.827 | 0.862 | 0.820 |

## 5. Hand errors by kind (tIoU >0, pooled)

False positives (predicted hand contacts with no match) and false negatives (labelled hand contacts with no match). "No labelled contact" is the pass-in-front error of 2D methods; "labelled on another hold" means the hand is on a hold, but the track names a neighbour.

| Track | FP: no labelled contact | FP: labelled on another hold | FP: split contact | FN: nothing predicted | FN: predicted on another hold | FN: merged | FN: shorter than 1 s | FN: wall push |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Track 1 | 4 | 74 | 13 | 25 | 18 | 5 | 28 | 4 |
| Track 2 v1 | 1 | 34 | 3 | 11 | 5 | 13 | 26 | 4 |
| Track 2 v2 | 0 | 34 | 5 | 17 | 6 | 11 | 28 | 4 |
| Track 2 v3 | 3 | 23 | 6 | 14 | 6 | 14 | 28 | 4 |
| Track 3 | 4 | 92 | 6 | 18 | 31 | 14 | 27 | 4 |
