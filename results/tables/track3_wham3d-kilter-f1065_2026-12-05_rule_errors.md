# Track 3 errors on Kilter — wham3d-kilter-f1065_2026-12-05, rule

Config tuned on The Way Up, applied unchanged, tIoU ≥0.5. Unmatched events are classified by what the same limb does at the same time in the ground truth (FP) or in the predictions (FN).

| Kind | r1 | r2 | r3 | r4 | r5 | r6 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP | 44 | 13 | 67 | 13 | 9 | 31 | 177 |
| FP: right hold, timing off | 4 | 0 | 3 | 2 | 0 | 1 | 10 |
| FP: wrong hold | 2 | 1 | 9 | 2 | 2 | 3 | 19 |
| FP: no contact | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| FN: right hold, timing off | 5 | 0 | 4 | 3 | 0 | 4 | 16 |
| FN: another hold predicted | 0 | 0 | 1 | 0 | 1 | 1 | 3 |
| FN: no body | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| FN: too far | 1 | 3 | 2 | 1 | 0 | 1 | 8 |
| FN: wall push w | 5 | 0 | 3 | 3 | 1 | 6 | 18 |

Hold density (medians over the route's videos; pixels in the 1080×1920 video):

| Route | holds per video | nearest other hold (centre distance) | box size |
| --- | --- | --- | --- |
| r1 | 16 | 87.1 | 34.7 |
| r2 | 9 | 49.5 | 34.8 |
| r3 | 18 | 86.9 | 36.6 |
| r4 | 11 | 101.0 | 36.8 |
| r5 | 12 | 71.5 | 35.9 |
| r6 | 17 | 70.0 | 36.4 |
