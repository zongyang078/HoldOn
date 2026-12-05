# Dataset schema — The Way Up and Kilter

The Way Up: inspected on 2026-11-06 from the full Zenodo `dataset.zip` (all 22 recordings). Kilter (our recordings): [last section](#kilter-self-recorded).
Loader: `holdon.data.wayup`. Alignment images: `scripts/check_alignment.py` → `results/alignment/`.

## Folder layout

```
dataset/
├── README.md                     # original dataset description
├── participant_form_data.csv     # participant demographics, see below
├── topo_green.png, topo_orange.png
└── p1, p2a, p2b, p3 … p10/       # 11 recordings, 10 participants
    ├── {green,orange}.mp4                    # USED: 720×1280, 25 fps
    ├── {green,orange}_large.mp4              # not used (4K / 50 fps)
    ├── {green,orange}_holdUsage.csv
    ├── {green,orange}_routeAnnotation.json
    └── {green,orange}_bolt_holes.json
```

- **`p2a` and `p2b` are the same climber (participant 2).** LOPO must hold out both together;
  `holdon.data.splits.lopo_folds` does this via `wayup.participant_of`.
- Video id convention used in this repo: `<recording>_<route>`, e.g. `p2b_orange`.

## Processed videos `{route}.mp4`

All 22: 720×1280 (portrait), 25.0 fps, 967–4707 frames. Container frame count equals the number
of decodable frames (checked by full decode on p4/p7/p8 green). Videos are stabilized, so hold boxes
are static; the last frames show black borders from the stabilizing warp.

## `{route}_holdUsage.csv` — contact labels

```
p1,startFrame,endFrame,framesOccluded
rh 2,47,239,"59-69, 133-195, 236-239"
lh2,73,166,"73-78, 133-166"
rf 0,100,194,
```

| Column (position) | Header | Content |
| --- | --- | --- |
| 0 | **the recording name** (`p1`, `p2a`, …), not a column name | Label `<limb><hold>` |
| 1 | `startFrame` | First contact frame, int |
| 2 | `endFrame` | Last contact frame, int |
| 3 | `framesOccluded` | Comma-separated `a-b` ranges, quoted if more than one; empty if none |

- Read columns **by position**, because header cell 0 differs per file.
- Label: two letters (`l`/`r` + `h`/`f`), then a hold id or `w` (pushing on the wall without a hold).
  Usually there is a space (`rh 2`), but 3 rows have none (`lh2`). Regex: `\s*([lr][hf])\s*(\d+|w)\s*`.
- One row does not match: `p4/green` line 27, `lf (wrong hold),854,864,`. The loader skips it with
  a warning (the hold is unknown, so it cannot be matched by limb + hold).
- **Frames are 0-based** (10 videos have `startFrame = 0`).
- In p4/p7/p8 green, `endFrame` equals the frame count (one past the last frame) for 4 rows each; the
  loader clips to `num_frames - 1` when `num_frames` is given.
- Occlusion ranges are all `a-b` (680 tokens), inclusive, and lie inside the event interval.
- Counts: 940 rows = 481 hand + 459 foot, matching the paper. After skipping the `wrong hold` row the
  loader yields 939 events (481 hand, 458 foot); 489 have at least one occluded range.
- `w` events: hands 4, feet 27.

## `{route}_routeAnnotation.json` — hold boxes

```json
{"holds": [{"topLeftCorner": {"x": 227, "y": 1030},
            "bottomRightCorner": {"x": 493, "y": 1042},
            "isFoothold": true}, ...]}
```

- Pixel coordinates in the 720×1280 processed video, origin top-left.
- **No explicit id: the hold id is the list index**, matching the numbers in `topo_*.png`
  (checked visually; max label id = number of holds − 1 in every file).
- Green: 22 holds (0–21); orange: 31 holds (0–30). Hold 0 is the wide strip at the bottom of the wall
  (start ledge), used mostly by feet.
- Boxes line up on the first and last frame of all 22 videos (`results/alignment/*.jpg`).

## `{route}_bolt_holes.json` — wall reference

| Key | Shape | Meaning |
| --- | --- | --- |
| `img_coords` | N×2 | Pixel coordinates of reference points |
| `world_coords` | N×3 | Wall coordinates, `z = 0`; x in 0–135, y in 0–510 (very likely cm) |
| `homography_mat` | 3×3 | Maps **image pixels → wall (x, y)**; absent in one file |

- 21 files: N = 4 and `homography_mat` present; applying it to `img_coords` reproduces `world_coords`.
- **`p2a/green`: N = 350 and no `homography_mat`.** The loader estimates it with
  `cv2.findHomography(..., RANSAC, 5.0)`: 350/350 inliers, median reprojection error 1.2, p95 2.2 (wall units).
- Wall y axis points up (image y points down).
- **20 of the 22 four-point files list the two top bolt holes in swapped order** (image x of wall
  `(0, 510)` is right of `(135, 510)`), so their stored `homography_mat` maps a twisted quadrilateral
  and is wrong away from the four points. `holdon.preprocessing.homography.fix_bolt_hole_order` restores
  the order; then all 22 fit one pinhole camera (focal 590 px) within 2.5 px
  ([results/tables/track3_wall_pose.md](../results/tables/track3_wall_pose.md)). `WallReference.homography`
  still holds the stored matrix; Track 3 uses the repaired wall pose.
- Units are centimetres: hold boxes mapped to the wall are 10 × 9 cm (median).

## `participant_form_data.csv` — participant demographics

Shared inside `wayup.zip`. Use only for grouped analysis; never report individual values or link
them to people in videos or figures. 10 rows (`Participant ID` 1–10);
some free-text cells contain newlines, so read with a CSV parser, not line by line.

Columns: `Participant ID`, `Age`, `height (in cm)`, `gender`, `For how long have you been climbing?`,
`How often do you climb?`, `Do you prefer rope climbing or bouldering?`,
`Do you mostly climb in the gym or outdoors?`, `Is there anything else you would like to tell us?`, `notes`.

For the experience breakdown use `For how long have you been climbing?` (4 categories, no missing values).

## Kilter (self-recorded)

Recorded 2026-11 on one LED board at its lowest angle, 15° overhang: 6 routes (V0–V1),
6 climbers, 15 climbs recorded plus one empty-board clip per route. 14 climbs are used (one not
completed); `k04_c4_r1` is excluded (repeated foot slips, contacts too ambiguous to label). Climber ids are
anonymous (`c1`–`c6`); the mapping to people is kept off the repo.

```
data/raw/kilter/
├── original/IMG_*.MOV        # iPhone originals: 2160×3840 portrait, HEVC 10-bit HDR (HLG), ~59.94 fps VFR
├── manifest.csv              # one row per original: kind, clip_id, route, climber, trim points, exclude
├── clips/{clip_id}.mp4       # processed: 1080×1920 portrait, H.264 SDR BT.709, constant 25 fps, no audio
└── annotations/
    ├── {route}_routeAnnotation.json     # hold boxes
    ├── {route}_bolt_holes.json          # main (adjustable) panel corners (+ homography)
    └── {route}_kicker_bolt_holes.json   # fixed kicker corners (+ homography)
```

- Distribution: `kilter.zip` on the team Drive (next to `wayup.zip`) holds `manifest.csv`, `clips/`,
  `annotations/` and the labels of the clips in use; `original/` stays with the recorder. Build it with
  `python3 scripts/package_kilter.py` (file list from the manifest; put the printed SHA-256 into
  `configs/paths.yaml` → `shared.kilter_zip_sha256`), install with
  `python3 scripts/install_data.py ~/Downloads/kilter.zip`.
- `exclude = yes` in the manifest leaves a clip out of the dataset (files stay on disk; reason in
  `notes`). Loaders and scripts must skip excluded rows.
- `clip_id`: climbs `k{nn}_{climber}_{route}` (`nn` in recording order), empty boards `e_{route}`.
  Climbs end about 1 s after the finish is matched; down-climbing is cut. A climber may already
  touch the board in frame 0 (contacts then start at frame 0, as in some The Way Up videos).
- Conversion: `scripts/convert_kilter.py` (avconvert for trim + HDR→SDR tone mapping, then ffmpeg for
  constant frame rate). Plain ffmpeg tone mapping is not used: without zscale it washes out the LEDs.
- **Two planes.** The adjustable main panel hinges on a fixed kicker that carries the bottom two
  hold rows, so the board is not one plane. The annotation tool takes a 6-point outline, clockwise:
  main TL, main TR, hinge right, kicker bottom-right, kicker bottom-left, hinge left. The kicker is
  wider than the main panel, so its quad is taken at the main panel's width: the hinge points are
  where the main panel's side edges meet the hinge, and the kicker bottom points lie straight below
  them on the kicker's bottom edge. A homography needs only 4 coplanar points of known size, so
  holds on the wider kicker ends still map correctly (and are assigned to the kicker).
- `{route}_routeAnnotation.json`: The Way Up schema plus `role` from the LED colour: `start` (green,
  starting hand holds), `any` (blue, hands or feet), `finish` (pink, finishing hand holds), `foot`
  (yellow, feet only); `isFoothold` = role is `foot`. Also `panel` (`main` / `kicker`, from the
  quad that contains the box centre). Hold id = list index, sorted bottom to top, then left to
  right. Pixel coordinates of the processed clips.
  Drawn on the middle frame of the empty-board clip with `scripts/annotate_kilter_holds.py`.
  Camera check (phase correlation, full-resolution pixels): a route's climbs lie within 2 px of its
  empty clip's middle frame and drift ≤ 2 px within a clip; the first frame of `e_r4` / `e_r6` is
  shaken by ~10 px (record button), so do not annotate on frame 0. The tripod moved ~15 px between
  r1 and r2, so each route needs its own outline and boxes.
- `{route}_bolt_holes.json` (main panel) and `{route}_kicker_bolt_holes.json` (kicker): The Way Up
  schema, one plane each. `img_coords` = the plane's 4 corners (TL, TR, BR, BL); `world_coords` and
  `homography_mat` (image px → plane cm, y up, origin bottom-left of that plane) are added once
  `board_cm` is filled in `configs/kilter.yaml`: width 362, main panel 429 (hinge to top, along the
  surface), kicker 70 (bottom edge to hinge), measured with the iPhone Measure app (a few cm of
  error). Main panel at 15° overhang; Track 3 estimates each plane's pose from its homography, and
  15° can serve as a check. Both files load with `holdon.data.wayup.load_wall_reference`.
- Contact labels: `labels/{clip_id}_holdUsage.csv`, same format as The Way Up (header cell 0 = the
  clip id; frames 0-based inclusive, 25 fps). Written by `scripts/label_kilter.py`, which saves on
  every edit and resumes from the CSV; read with `holdon.data.wayup.load_hold_usage`.
  Conventions, following The Way Up: start = first frame the limb is on the hold, end = last frame;
  hold id = index in the route annotation; `w` = the limb pushes on the board without a route hold
  (including unlit, off-route holds); occluded ranges mark frames where the limb is hidden (mostly
  by the climber's body). Label what the climber actually did, even against the route rules (e.g. a hand on a yellow
  foot hold). Label every contact, however short: as in The Way Up, all labeled events
  count in the evaluation, `w` included ([interfaces.md §5](interfaces.md)).
- Label summary (14 used clips): 222 events (115 hands, 107 feet), 18 `w` events (all feet; several
  beginners never pushed on the board), hands occluded in 47 events (41%), feet in 15; 6 events on
  the kicker; 4 matches (both hands on one hold); 8 re-placements on the same hold; 15 contacts
  shorter than 1 s.
