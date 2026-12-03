# Track 3: anchoring WHAM's depth to the wall

Made by `scripts/check_depth_anchor.py` from `wham-vitposebox_2026-11-24` (2 videos). Focal length 590 px.

WHAM's absolute depth puts the body 0.3-0.6 m behind the wall plane, so the limbs reach holds above the
touched ones. Scaling each frame's body about the camera centre keeps every 2D projection and changes
only the absolute depth (`holdon.features.distance3d.anchor_scales`). Variants:

- **WHAM depth:** unchanged (the Phase 2 distance files).
- **2.5D fallback:** each limb vertex moved along its viewing ray onto the wall: in-plane distance only.
- **torso x m:** the pelvis placed x m in front of the wall plane.
- **limbs k=3:** the third-closest limb placed on the wall plane (label-free).

Each cell: labelled hold is the nearest hold (share of labelled contact frames) / median distance to the
labelled hold (m) / frame-level F1 of "nearest hold within a threshold" at the threshold chosen on the
other participants' videos
/ median body scale. Last column: mean held-out F1. `w` contacts are skipped. This checks the distances;
the Track 3 score itself is event-level.

| Variant | p3_orange | p8_orange | Mean F1 |
| --- | --- | --- | --- |
| WHAM depth (no anchoring) | 19.0% / 0.31 / 0.14 @ 0.09 / ×1.00 | 10.6% / 0.54 / 0.06 @ 0.59 / ×1.00 | **0.10** |
| 2.5D fallback (in-plane) | 70.3% / 0.02 / 0.62 @ 0.06 / ×1.00 | 75.4% / 0.01 / 0.68 @ 0.07 / ×1.00 | **0.65** |
| torso 0.10 m | 65.7% / 0.04 / 0.57 @ 0.08 / ×0.85 | 76.4% / 0.02 / 0.66 @ 0.13 / ×0.77 | **0.62** |
| torso 0.15 m | 73.9% / 0.02 / 0.65 @ 0.07 / ×0.83 | 83.1% / 0.00 / 0.74 @ 0.08 / ×0.75 | **0.69** |
| torso 0.20 m | 78.9% / 0.02 / 0.70 @ 0.09 / ×0.81 | 87.5% / 0.01 / 0.78 @ 0.07 / ×0.74 | **0.74** |
| torso 0.25 m | 74.9% / 0.01 / 0.67 @ 0.12 / ×0.80 | 87.9% / 0.02 / 0.77 @ 0.07 / ×0.72 | **0.72** |
| torso 0.30 m | 70.7% / 0.03 / 0.61 @ 0.23 / ×0.78 | 80.8% / 0.06 / 0.58 @ 0.06 / ×0.71 | **0.60** |
| limbs k=3, 0.00 m | 68.8% / 0.04 / 0.61 @ 0.11 / ×0.76 | 84.0% / 0.03 / 0.73 @ 0.08 / ×0.72 | **0.67** |
| torso, offset chosen LOPO | torso 0.20 m, F1 0.70 @ 0.09 | torso 0.20 m, F1 0.78 @ 0.07 | **0.74** |
