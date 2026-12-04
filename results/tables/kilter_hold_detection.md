# Kilter hold detection (HSV LED colour)

Middle frame of each route's empty-board clip; a detection matches a manual box at IoU ≥ 0.3 (greedy, one-to-one). Thresholds were set on r1, r3 only. Role = detected LED colour equals the manual role. Settings: `configs/kilter.yaml` → `hold_detection`; code: `holdon.models.hold_detection`.

## Per route

| Route | split | manual | detected | matched | precision | recall | role correct | mean IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | dev | 16 | 14 | 14 | 1.00 | 0.88 | 14/14 | 0.54 |
| r2 | held-out | 9 | 7 | 6 | 0.86 | 0.67 | 6/6 | 0.58 |
| r3 | dev | 18 | 13 | 13 | 1.00 | 0.72 | 13/13 | 0.56 |
| r4 | held-out | 11 | 10 | 10 | 1.00 | 0.91 | 10/10 | 0.65 |
| r5 | held-out | 12 | 9 | 9 | 1.00 | 0.75 | 9/9 | 0.52 |
| r6 | held-out | 17 | 13 | 12 | 0.92 | 0.71 | 12/12 | 0.62 |

## Per role, pooled over routes

| Role | split | manual | detected | matched | precision | recall | role correct | mean IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| start | dev | 4 | 4 | 4 | 1.00 | 1.00 | 4/4 | 0.55 |
| any | dev | 10 | 9 | 9 | 1.00 | 0.90 | 9/9 | 0.56 |
| finish | dev | 4 | 4 | 4 | 1.00 | 1.00 | 4/4 | 0.46 |
| foot | dev | 16 | 10 | 10 | 1.00 | 0.62 | 10/10 | 0.57 |
| all | dev | 34 | 27 | 27 | 1.00 | 0.79 | 27/27 | 0.55 |
| start | held-out | 8 | 7 | 7 | 1.00 | 0.88 | 7/7 | 0.64 |
| any | held-out | 17 | 17 | 17 | 1.00 | 1.00 | 17/17 | 0.61 |
| finish | held-out | 6 | 5 | 4 | 0.80 | 0.67 | 4/4 | 0.51 |
| foot | held-out | 18 | 10 | 9 | 0.90 | 0.50 | 9/9 | 0.58 |
| all | held-out | 49 | 39 | 37 | 0.95 | 0.76 | 37/37 | 0.60 |
