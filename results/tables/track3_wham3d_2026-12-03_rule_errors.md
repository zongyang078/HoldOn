# Track 3 errors — wham3d_2026-12-03, rule

Held-out predictions (LOPO), tIoU ≥0.5. Unmatched events are classified by what the same limb does at the same time in the ground truth (FP) or in the predictions (FN).

| Kind | green | orange | all |
| --- | --- | --- | --- |
| TP | 361 | 314 | 675 |
| FP: right hold, timing off | 52 | 52 | 104 |
| FP: wrong hold | 28 | 96 | 124 |
| FP: no contact | 4 | 6 | 10 |
| FN: right hold, timing off | 62 | 55 | 117 |
| FN: another hold predicted | 15 | 28 | 43 |
| FN: no body | 8 | 12 | 20 |
| FN: too far | 29 | 24 | 53 |
| FN: wall push w | 20 | 11 | 31 |

Hold density (medians over the route's videos; pixels in the 720×1280 video):

| Route | holds per video | nearest other hold (centre distance) | box size |
| --- | --- | --- | --- |
| green | 22 | 73.5 | 22.2 |
| orange | 31 | 51.2 | 18.3 |
