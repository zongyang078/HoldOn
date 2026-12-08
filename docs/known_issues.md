# Known issues and limitations

Dataset quirks (`p2a` / `p2b` are one climber, an unparseable label row, a missing homography) are listed with the formats in
[dataset_schema.md](dataset_schema.md); 2D pose problems and their fixes (belayer tracking, GPU set-up) in
[external/pose2d/README.md](../external/pose2d/README.md); WHAM set-up in
[external/wham/README.md](../external/wham/README.md).

## Methods and results

- **Short contacts are missed.** LOPO tuning picks a 2.0 s minimum duration for Tracks 1 and 3, which leaves
  out **137 of the 939 contacts** (34 of 222 on Kilter), and 1.0 s for Track 2 (40 of 939; 15 of 222); The Way
  Up's own rule is 0.5 s. The 2 s mainly suppresses a gripping hand touching the neighbouring box. Track 1's
  short-contact rule (one hold per limb) raises the recall of contacts under 2 s from 0.41 to 0.72 (Kilter
  0.73) but is reported as a variant, not as Track 1 ([final report §6.2](final_report.md)); it does not help
  at tIoU ≥ 0.5 and is not applied to Tracks 2 and 3.
- **Wall pushes (`w`) are never predicted** by any track: 31 of 939 events in The Way Up, 18 of 222 in Kilter,
  always counted as false negatives ([interfaces.md §5](interfaces.md)).
- **Track 3 on the orange route:** event F1 0.800 vs 0.863 on green at tIoU > 0; the labelled hold is the
  nearest one in 83.1% of contact frames vs 93.7%. The orange route has more, smaller and closer holds
  (31 vs 22 per video, nearest other hold 51 vs 74 px), so a few centimetres of 3D error land on a neighbouring
  hold: 96 of the 124 wrong-hold false positives are on orange
  ([errors](../results/tables/track3_wham3d_2026-12-03_rule_errors.md)).
- **WHAM's absolute depth is unusable (not fixed, replaced by an assumption).** WHAM places the body 0.3–0.6 m
  behind the wall plane (median body scale 0.69–0.84), so its distances pick a hold above the labelled one
  (frame F1 0.17). Track 3 instead scales each frame's body about the camera centre so that the pelvis lies
  0.20 m in front of the wall (`configs/track3.yaml` → `depth_anchor`, chosen by every LOPO fold): the labelled
  hold becomes the nearest in 88.4% of contact frames instead of 11–30%, frame F1 0.81, against 0.75 with no
  depth at all (2.5D) and 0.77 for a limb anchor ([depth anchoring](../results/tables/track3_depth_anchor.md)).
  The pelvis offset is an assumption; steep overhangs and climbers leaning far out are untested.
- **Track 3 feet:** on Kilter foot F1 is 0.839 (hands 0.924) and occluded foot frames are recalled at 0.745:
  the cause is not analysed yet.
- **Track 2 starts occluded Kilter foot contacts late.** Occluded foot frames are recalled at 0.521 by
  Track 2 v1 (Track 1: 0.844), although every one of these contacts is found. Only 15 Kilter foot contacts
  have occluded frames (831 frames); 12 are on the first foot holds of the route, and 10 are hidden from
  the moment the foot lands. All missed frames lie *before* the predicted start: Track 2 begins the contact
  when the foot becomes visible (for example `k07_c2_r3`: hidden frames 27–96, predicted start 95). The Way
  Up gives it few such examples to learn from (990 occluded of 57,466 foot contact frames), so a low-confidence
  foot keypoint reads as "no contact". With the SVM the 3D cues recover part of it (v2: 0.721); v3 decodes
  with a higher score threshold and starts these contacts even later (0.461)
  ([final report §6.4](final_report.md)). The cost is in tIoU, not in found contacts.

## Cameras and geometry

- **The Way Up intrinsics are unknown;** Track 3 fits one focal length (590 px) to the bolt holes of all videos.
- **20 of the 22 `*_bolt_holes.json` files list the two top bolt holes in swapped order,** so their stored
  `homography_mat` is wrong away from the four points. Track 1 and Track 2 do not use it; the 3D line repairs
  the order before computing the wall pose.
- **Kilter focal length cannot be fitted from the board corners.** The main panel appears almost
  fronto-parallel (camera pitched up at the 15° overhang), so `scripts/kilter_wall_pose.py` runs to the edge
  of its search range and finds ~0° tilt. Use the lens instead: iPhone 15 Pro at 0.8× zoom from about 3–4 m,
  roughly 1000–1150 px on the 1920 px side; Track 3 uses 1065 px (`configs/track3.yaml` →
  `kilter.focal_length_px`), which puts the camera 4.2 m from the main panel (5.7 m at the 1× camera's
  1450 px). Its "main tilt ≈ 15°" check assumes a level camera and does not apply. The ~10 cm gap and ~1–2°
  fold fitted at the hinge are below what this head-on view resolves, so the kicker (4 holds) is approximate.

## Kilter data

- One camera position, one board angle (15°), easy routes (about V0–V1), 6 climbers, several of them
  beginners: a narrow generalization test, reported as such.
- `k04_c4_r1` is excluded (repeated foot slips, contacts too ambiguous to label); scripts skip rows with
  `exclude = yes` in the manifest.
- Board sizes were measured with the iPhone Measure app (a few cm of error).
- **Hold detection misses half of the foot holds.** The yellow foot LEDs are pale and close in hue to the
  beige holds (median saturation ~100 vs ~35–60), so `scripts/detect_kilter_holds.py` finds 0.50 of them on
  the held-out routes (hand holds 0.90). Track 1 on detected boxes therefore loses most foot contacts (feet
  F1 0.540 vs 0.878 on manual boxes). Detection works on an empty-board frame; a climber in front of an LED
  would hide it. A learned detector (YOLO) was planned as optional and not built.
- **Pixel thresholds do not carry over by resolution.** Kilter is 1080×1920 and filmed closer, so holds and
  climbers are ~1.9× larger in pixels. Track 1's `distance_px` was nevertheless applied unchanged; scaling it
  by the climber-height ratio did not improve F1 ([final report §5.2](final_report.md)).

## Environment

- The demo videos are written as MPEG-4 Part 2 (`mp4v`): OpenCV's H.264 path on Windows falls back to Media
  Foundation at ~50 Mbit/s. With `ffmpeg` on the PATH `scripts/make_demo.py` / `assemble_demo.py` re-encode to
  H.264 (needed for PowerPoint and browsers); otherwise play them in VLC or QuickTime. The delivered video,
  `deliverables/demo/HoldOn_Demo.mp4` (from `results/demo-v2_2026-12-05/`), is H.264 (ffmpeg 9.1, CRF 23, 10 MB for 95 s).
- The demo video is for course use only (class presentation, submission). Its Kilter clip (k09) shows climber
  c5, whose consent to appear could not be confirmed in writing. Do not post the video publicly; for any public
  version, drop or blur that clip.
- SMPL files (needed by WHAM) are licensed per person: whoever runs WHAM registers at smpl.is.tue.mpg.de.
  No other model needs an account; pose weights download automatically.
