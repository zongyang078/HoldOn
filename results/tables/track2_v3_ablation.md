# Track 2 ablation

Made by `scripts/run_ablation.py` from `configs/track2_v3.yaml` (run `v3`, pose `rtmw-x-384_2026-11-18`, distances `wham3d_2026-12-03`). The Way Up, 22 videos, leave-one-participant-out; every variant is retrained and its decoding re-tuned on the training participants only. Macro average over videos; hand counts pooled at tIoU > 0. Candidate rows are the same in every variant (chosen by 2D distance), so removing a group only removes columns.

Feature groups of the full model: overlap2d, stillness, context, distance3d (`holdon.features.build`).

| Variant | F1 @>0 | F1 @≥0.3 | F1 @≥0.5 | Δ F1 @>0 | hands F1 | feet F1 | hand precision | false hand contacts | correct hand contacts | occluded hand frames | occluded foot frames |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all cues | 0.917 | 0.901 | 0.866 | — | 0.898 | 0.938 | 0.933 | 32 | 415 of 481 | 0.862 | 0.732 |
| without 2D overlap | 0.840 | 0.816 | 0.760 | -0.077 | 0.809 | 0.871 | 0.826 | 87 | 384 of 481 | 0.776 | 0.859 |
| without stillness | 0.921 | 0.914 | 0.876 | +0.004 | 0.904 | 0.939 | 0.947 | 23 | 414 of 481 | 0.865 | 0.715 |
| without temporal context | 0.919 | 0.902 | 0.857 | +0.002 | 0.900 | 0.941 | 0.933 | 31 | 417 of 481 | 0.864 | 0.771 |
| without 3D distance | 0.917 | 0.899 | 0.863 | +0.000 | 0.906 | 0.929 | 0.933 | 33 | 423 of 481 | 0.863 | 0.670 |
| 3D distance only (+ context) | 0.836 | 0.815 | 0.751 | -0.080 | 0.793 | 0.881 | 0.823 | 86 | 372 of 481 | 0.760 | 0.858 |
