# Track 2 ablation

Made by `scripts/run_ablation.py` from `configs/track2_v2.yaml` (run `v2`, pose `rtmw-x-384_2026-11-18`, distances `wham3d_2026-12-03`). The Way Up, 22 videos, leave-one-participant-out; every variant is retrained and its decoding re-tuned on the training participants only. Macro average over videos; hand counts pooled at tIoU > 0. Candidate rows are the same in every variant (chosen by 2D distance), so removing a group only removes columns.

Feature groups of the full model: overlap2d, stillness, context, distance3d (`holdon.features.build`).

| Variant | F1 @>0 | F1 @≥0.3 | F1 @≥0.5 | Δ F1 @>0 | hands F1 | feet F1 | hand precision | false hand contacts | correct hand contacts | occluded hand frames | occluded foot frames |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all cues | 0.910 | 0.888 | 0.846 | — | 0.889 | 0.933 | 0.917 | 39 | 415 of 481 | 0.852 | 0.732 |
| without 2D overlap | 0.845 | 0.822 | 0.748 | -0.066 | 0.804 | 0.889 | 0.815 | 93 | 385 of 481 | 0.794 | 0.858 |
| without stillness | 0.913 | 0.898 | 0.855 | +0.003 | 0.892 | 0.936 | 0.928 | 33 | 413 of 481 | 0.865 | 0.774 |
| without temporal context | 0.905 | 0.877 | 0.830 | -0.005 | 0.878 | 0.935 | 0.906 | 45 | 411 of 481 | 0.857 | 0.824 |
| without 3D distance | 0.915 | 0.896 | 0.853 | +0.005 | 0.899 | 0.931 | 0.923 | 38 | 422 of 481 | 0.872 | 0.734 |
| 3D distance only (+ context) | 0.835 | 0.818 | 0.744 | -0.075 | 0.793 | 0.878 | 0.829 | 79 | 370 of 481 | 0.755 | 0.858 |
