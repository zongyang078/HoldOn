# Track 3 Kilter board pose (two planes)

Made by `scripts/kilter_wall_pose.py`. Pinhole camera, principal point at the image centre (1080×1920),
all 6 routes with one focal length (`holdon.preprocessing.homography`).

- **Focal length used: 1450 px** (`configs/track3.yaml` → `kilter.focal_length_px`, iPhone 1x main
  camera). Corners alone do not pin it: summed squared corner error 140.6 px² at 500 px,
  149.1 px² at 1450 px, 160.8 px² at 2200 px; corner-only minimum 500 px (at the edge of the search range)
  (main panels only 500 px; sqrt(w² + h²) = 2203 px).
- Hold boxes mapped onto their plane:
  main: median 16.0 × 12.7 cm (79 holds)
  kicker: median 11.8 × 11.2 cm (4 holds)
- Expected: hinge gap close to 0 cm. Tilt from vertical assumes a level camera; the phone was aimed up
  at the board, so the main panel's 15° overhang is not visible in it.

| Route | Holds (kicker) | Main RMS px | Kicker RMS px | Hinge gap cm | Angle between planes ° | Main tilt ° | Kicker tilt ° | Camera in main-panel coords x, y, distance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | 16 (0) | 4.64 | 0.76 | 11.8 | 2.4 | -0.0 | 1.8 | 1.69, 2.68, 5.70 |
| r2 | 9 (1) | 4.96 | 0.88 | 11.7 | 1.6 | -0.5 | 0.3 | 1.68, 2.68, 5.68 |
| r3 | 18 (0) | 4.96 | 0.88 | 11.7 | 1.6 | -0.5 | 0.3 | 1.68, 2.68, 5.68 |
| r4 | 11 (2) | 4.96 | 0.88 | 11.7 | 1.6 | -0.5 | 0.3 | 1.68, 2.68, 5.68 |
| r5 | 12 (1) | 4.96 | 0.88 | 11.7 | 1.6 | -0.5 | 0.3 | 1.68, 2.68, 5.68 |
| r6 | 17 (0) | 4.96 | 0.88 | 11.7 | 1.6 | -0.5 | 0.3 | 1.68, 2.68, 5.68 |
