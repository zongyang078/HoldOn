# Track 3 Kilter board pose (two planes)

Made by `scripts/kilter_wall_pose.py`. Pinhole camera, principal point at the image centre (1080×1920),
all 6 routes with one focal length (`holdon.preprocessing.homography`).

- **Focal length used: 1065 px** (`configs/track3.yaml` → `kilter.focal_length_px`, iPhone lens value
  of the recording setup). Corners alone do not pin it: summed squared corner error 140.6 px² at 500 px,
  144.7 px² at 1065 px, 160.8 px² at 2200 px; corner-only minimum 500 px (at the edge of the search range)
  (main panels only 500 px; sqrt(w² + h²) = 2203 px).
- Hold boxes mapped onto their plane:
  main: median 16.0 × 12.7 cm (79 holds)
  kicker: median 11.8 × 11.2 cm (4 holds)
- Check: the camera distance scales with the focal length (4.2 m at 1065 px, 5.7 m at
  1450 px for r1); the clips were filmed from about 3-4 m.
- Expected: hinge gap close to 0 cm. Tilt from vertical assumes a level camera; the phone was aimed up
  at the board, so the main panel's 15° overhang is not visible in it.

| Route | Holds (kicker) | Main RMS px | Kicker RMS px | Hinge gap cm | Angle between planes ° | Main tilt ° | Kicker tilt ° | Camera in main-panel coords x, y, distance (m) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | 16 (0) | 4.60 | 0.77 | 9.7 | 1.8 | -0.0 | 1.4 | 1.75, 2.68, 4.19 |
| r2 | 9 (1) | 4.88 | 0.88 | 9.7 | 1.2 | -0.4 | 0.2 | 1.75, 2.70, 4.18 |
| r3 | 18 (0) | 4.88 | 0.88 | 9.7 | 1.2 | -0.4 | 0.2 | 1.75, 2.70, 4.18 |
| r4 | 11 (2) | 4.88 | 0.88 | 9.7 | 1.2 | -0.4 | 0.2 | 1.75, 2.70, 4.18 |
| r5 | 12 (1) | 4.88 | 0.88 | 9.7 | 1.2 | -0.4 | 0.2 | 1.75, 2.70, 4.18 |
| r6 | 17 (0) | 4.88 | 0.88 | 9.7 | 1.2 | -0.4 | 0.2 | 1.75, 2.70, 4.18 |
