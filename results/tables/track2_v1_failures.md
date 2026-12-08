# Failure cases — Track 2 v1 (SVM on 2D cues)

Made by `scripts/make_failure_gallery.py` from `results/track2/rtmw-x-384_2026-11-18_v1/events_lopo.csv` (The Way Up, held-out LOPO events), matching at tIoU > 0. Kinds: `holdon.evaluation.failures`.

| Error | Kind | hands | feet |
| --- | --- | --- | --- |
| false positive | false contact: no labelled contact of this limb | 1 | 5 |
| false positive | false contact: labelled on another hold | 34 | 7 |
| false positive | false contact: one contact reported in pieces | 3 | 0 |
| false negative | missed: nothing predicted for this limb | 11 | 8 |
| false negative | missed: predicted on another hold | 5 | 3 |
| false negative | missed: merged with the next contact on the hold | 13 | 7 |
| false negative | missed: contact shorter than 1 s | 26 | 4 |
| false negative | missed: wall push (never predicted) | 4 | 27 |

Missed hand contacts (not wall pushes): 55, median occluded fraction 0.82.

### Would Track 3's 3D distance pick the labelled hold? (`wham3d_2026-12-03`)

For each wrong-hold error: the share of its frames in which the limb is closer in 3D to the labelled hold than to the predicted one.

| Error | limbs | errors | 3D closer to the labelled hold in most frames | median share of frames |
| --- | --- | --- | --- | --- |
| false positive | hands | 34 | 22 | 0.82 |
| false positive | feet | 7 | 4 | 0.97 |
| false negative | hands | 5 | 5 | 0.70 |
| false negative | feet | 2 | 0 | 0.14 |

## Gallery ([figure](../figures/track2_v1_failure_gallery.png))

| # | Kind | Video | Time (s) | Limb | Predicted hold | Labelled hold |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | false contact: no labelled contact of this limb | p8_green | 0.2–1.6 | left hand | 1 | — |
| 2 | false contact: no labelled contact of this limb | p1_green | 112.6–118.2 | left foot | 14 | — |
| 3 | false contact: no labelled contact of this limb | p4_orange | 46.3–49.2 | left foot | 26 | — |
| 4 | false contact: labelled on another hold | p6_green | 34.4–46.5 | right hand | 11 | 13 |
| 5 | false contact: labelled on another hold | p7_green | 22.4–29.6 | right hand | 11 | 13 |
| 6 | missed: nothing predicted for this limb | p2a_green | 49.8–55.6 | left hand | — | 18 |
| 7 | missed: nothing predicted for this limb | p5_green | 66.8–71.1 | left hand | — | 13 |
| 8 | missed: predicted on another hold | p5_green | 11.6–17.0 | left hand | 6 | 7 |
