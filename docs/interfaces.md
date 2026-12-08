# Interfaces between the three lines

The single place where the three lines agree on file formats, APIs and the evaluation protocol. If something
here is unclear, this file is wrong: fix it in your PR. Who owns what and the team rules:
[agreements.md](agreements.md); dataset files: [dataset_schema.md](dataset_schema.md).

- **FIXED**: validated and used by code; change only with a note in the PR description.
- **FLEXIBLE**: the constraints listed are fixed; the rest is the owner's choice. Record the choice
  in the version folder's `MANIFEST.md` or in this file.

```
wayup.zip ───┬── external/pose2d ──> pose2d/<version>/ ──┬──> Track 1 (2D line)   ──┐
kilter.zip   │        (2D line)                          └──> Track 2 features     │
(test only)  │                                                (learning line)      ├──> events_lopo.csv ──> evaluation
             └── external/wham ──> distance3d/<version>/ ──┬──> Track 3 rule        │    (all tracks)        (learning line)
                      (3D line)                             └──> Track 2 features ──┘
```

## 1. Common conventions — FIXED

| Thing | Convention |
| --- | --- |
| Video id | `<recording>_<route>`, e.g. `p2b_orange`; 22 videos (`wayup.list_recordings` × `wayup.ROUTES`) |
| Frames | 0-based index into the processed `{route}.mp4`, 25 fps; intervals are inclusive `[start, end]` |
| Image coordinates | pixels in the processed 720×1280 (portrait) video, origin top-left |
| Limbs | `left_hand, right_hand, left_foot, right_foot`, always in this order (`holdon.events.LIMBS`) |
| Hold id | string of the hold's index in `{route}_routeAnnotation.json` (`"0"` … `"30"`); `"w"` = pushing on the wall, ground truth only |
| Splits | LOPO over 10 participants (`holdon.data.splits.lopo_folds` with `wayup.participant_of`; `p2a` + `p2b` = participant 2). A video's predictions must come from a model trained and tuned without its participant |
| Official data versions | `configs/paths.yaml` → `versions`. Read them from there; never hard-code a version folder |

## 2. Ground truth — FIXED

```python
from holdon.data import wayup
rec = wayup.load_recording("data/raw/wayup", "p1", "green", num_frames=4707)
rec.events      # list[LabeledEvent]: .event (ContactEvent, score 1.0) and .occluded ((a, b), ...)
rec.holds       # list[Hold]: hold_id, x1, y1, x2, y2, is_foothold
rec.wall        # WallReference: bolt-hole img/world coordinates and image->wall homography
```

939 events in total (481 hand, 458 foot; one unparseable row skipped). Pass `num_frames`
(from `video_info` or the pose file) so the few end frames one past the video are clipped.
Quirks: [dataset_schema.md](dataset_schema.md).

## 3. 2D pose — FIXED (2D line)

- Files: `data/interim/pose2d/<version>/<video_id>.npz`, one per video, all 22 videos. Written by
  `external/pose2d/run_pose2d.py`; read with `holdon.data.external.load_pose2d(path)`; take keypoints by
  name: `pose.track("left_wrist")`.
- `versions.pose2d` (RTMW, 133 keypoints incl. fingertips and toes) is the pose input for every track;
  `versions.pose2d_vitpose` (17 keypoints) feeds WHAM and the comparison with the paper.
- Scores are on a model-specific scale (RTMW about 0–10, ViTPose 0–1): thresholds go in configs, per model.

File format (`format_version` 2), one compressed NumPy archive per video:

| Key | dtype, shape | Content |
| --- | --- | --- |
| `keypoints` | float32 (T, K, 2) | pixel `x, y` in the processed 720×1280 video |
| `scores` | float32 (T, K) | per-keypoint confidence (scale depends on the model, see below) |
| `bbox` | float32 (T, 4) | climber box `x1, y1, x2, y2` given to the pose model |
| `num_persons` | int16 (T,) | person boxes detected in the frame (> 1: another person visible) |
| `all_boxes` | float32 (T, 8, 4) | every detected person box (up to 8), NaN-padded; allows re-selecting the climber offline |
| `route_region` | float32 (4,) | region the climber box was restricted to (NaN if `--no-route-filter`) |
| `keypoint_set` | str | `coco17` (K = 17) or `coco_wholebody133` (K = 133) |
| `keypoint_names` | str (K,) | name of each keypoint column |
| `video_id`, `model`, `detector` | str | identifiers |
| `fps`, `width`, `height` | scalar | from the video header |
| `source_num_frames` | int32 | frame count in the video header |
| `format_version` | int32 | `2` (v1 files had no `all_boxes` / `route_region` and could track the belayer; do not use them) |

- Row `t` is frame `t` (0-based), matching the frame numbers in `*_holdUsage.csv`.
  T normally equals `source_num_frames`; it is smaller only if the end of a video could not be decoded.
- Frames with no detected person: `keypoints` and `bbox` are NaN, `scores` are 0.
- **Climber selection:** a detected person is a candidate only if at least half of its box lies inside
  the route region (bounding box of all hold boxes in `*_routeAnnotation.json`, grown by 80 px). Among
  candidates the tracker follows the previous frame's box (IoU, then nearest centre). Without this filter
  (v1) the tracker jumped to the belayer when the climber, small and high on the wall, was missed for a
  frame: in p1_green 71% of contact frames had the limb near the labeled hold, against 96–99% in clean videos.
  Checked on v1 output: the filter keeps 100% of frames where the climber was tracked and removes 91%
  of the frames where another person was tracked.
- Coordinates are raw model output: no smoothing and no confidence filtering (that is `holdon.preprocessing`).
- Keypoints are always selected by **name**, never by hard-coded index (`Pose2D.track("left_wrist")`).

**Keypoint names.**

`coco17`: `nose, left_eye, right_eye, left_ear, right_ear, left_shoulder, right_shoulder, left_elbow,
right_elbow, left_wrist, right_wrist, left_hip, right_hip, left_knee, right_knee, left_ankle, right_ankle`.

`coco_wholebody133` (MMPose order and names): the 17 COCO body points, then the feet
`left_big_toe, left_small_toe, left_heel, right_big_toe, right_small_toe, right_heel`, then `face_0 … face_67`,
then each hand (`left_*` first, then `right_*`) as `<side>_hand_root` followed by
`<side>_<finger><1-4>` for `thumb, forefinger, middle_finger, ring_finger, pinky_finger`
(`4` is the fingertip, e.g. `right_forefinger4`).

**Score scales.**

- `vitpose*`: heatmap maxima, roughly 0–1.
- `rtmw*`: SimCC confidences, **not** probabilities; typical values on The Way Up are 3–7 for visible
  points (measured on p1_green). Confidence thresholds must therefore be set per model in the config,
  never shared between models.

## 4. Contact events — FIXED (every track)

Code: `holdon.events.ContactEvent`; write and read only with `holdon.events.write_events` / `read_events`.
CSV with exactly these columns in this order, one row per event, header included:

| Field | Type | Meaning |
| --- | --- | --- |
| `video_id` | str | `<recording>_<route>`, e.g. `p2b_orange` (Kilter: the clip id) |
| `limb` | str | `left_hand`, `right_hand`, `left_foot` or `right_foot` |
| `hold_id` | str | index of the hold in `{route}_routeAnnotation.json` as a string (`"0"`, `"12"`); `"w"` only in ground truth |
| `start_frame` | int | first contact frame, 0-based, inclusive |
| `end_frame` | int | last contact frame, inclusive (`end_frame >= start_frame`) |
| `score` | float | confidence; orders predictions in greedy matching (higher first); ground truth uses 1.0 |

```
video_id,limb,hold_id,start_frame,end_frame,score
p1_green,left_hand,2,68,113,0.94
```

- One run of a track writes `results/<track>/<run name>/` with predictions for **all 22 videos** and the
  `config.yaml` it used. Reported numbers come from `events_lopo.csv`: each video predicted with the
  parameters tuned without its participant (written by `tune_track1.py`, `run_track2.py`, `run_track3.py`).
  `events.csv` holds an untuned run (`run_track1.py`). Example: `results/track1/rtmw-x-384_2026-11-18_wrist_ankle/`.
- Hold ids must be ids of the video's route (never `"w"`). Higher `score` = more confident.
- To turn distances or per-frame scores into events, use `holdon.models.rules.events_from_distances`
  (distance ≤ threshold) or `holdon.models.decoding.decode_events` (boolean mask), so all tracks share
  one minimum-duration and gap-merging rule (`min_duration_s`, `merge_gap_frames` in each track's config).

## 5. Evaluation — FIXED behaviour, FLEXIBLE code layout (learning line)

Shared by all three tracks; every rule in 5.1–5.6 is fixed. Implementation: `holdon.evaluation`
(`matching.py`: `tiou`, `match_events`; `metrics.py`: `video_counts`, `macro_metrics`, `evaluate`;
`grouped.py`: breakdowns; `report.py`: Markdown tables), tested in `tests/evaluation/`. Entry points:

```python
from holdon.evaluation.metrics import evaluate
table = evaluate(pred_by_video, gt_by_video, thresholds=[0.0, 0.3, 0.5], limbs=None)
# pred_by_video: {video_id: [ContactEvent]}, gt_by_video: {video_id: [ContactEvent or LabeledEvent]}
# -> {0.0: {"precision", "recall", "f1", "mean_tiou"}, 0.3: {...}, 0.5: {...}}  (macro over videos)
```

```bash
python3 scripts/evaluate.py results/track1/rtmw-x-384_2026-11-18_wrist_ankle/events_lopo.csv
# prints the table and writes metrics.md next to the events file
```

`metrics.md` contains all / hands / feet, each route, occluded vs visible frame recall and the
climber-experience groups (`configs/eval.yaml` → `experience`). `--out` changes the file name (Track 1
run folders already hold a `metrics.md` from `tune_track1.py`). Extra arguments may be added; the call
above must keep working.

### 5.1 Matching

1. A prediction can match a ground-truth event only with the **same `limb` and same `hold_id`**.
2. Temporal IoU on inclusive frame intervals: `tIoU = |Tp ∩ Tg| / |Tp ∪ Tg|`
   (e.g. `[0, 9]` vs `[5, 14]` → 5 / 15).
3. Greedy matching per video: predictions in descending `score`; each takes the unused eligible
   ground-truth event with the highest tIoU; the pair counts if it passes the threshold. Each event is
   used at most once. Matching is redone for every threshold.
4. Thresholds (`configs/eval.yaml`): `0.0` means tIoU **> 0** (any overlap); `0.3` and `0.5` mean tIoU **≥** t.
5. TP = matched prediction, FP = unmatched prediction, FN = unmatched ground truth. No true negatives.

### 5.2 Metrics

- Per video: `P = TP / (TP + FP)`, `R = TP / (TP + FN)`, `F1 = 2PR / (P + R)`; any of them is **0 when its
  denominator is 0** (e.g. a video without predictions has P = 0, not "undefined").
- **Macro average over all 22 videos** (each video weighs the same, no video is skipped).
- Mean tIoU: average tIoU over all matched pairs of all videos at the given threshold.
- Main number for comparisons: F1 at each threshold; the tuning objective is their mean (`mean_f1`).

### 5.3 Ground truth

- All labeled events count, including the 31 wall pushes (`hold_id = "w"`: 4 hands, 27 feet). No track
  predicts them, so they are FN for everyone; report this in the text.
- The unparseable `lf (wrong hold)` row (p4 green) is skipped by the loader; 939 events remain.

### 5.4 Breakdowns

| Breakdown | Definition |
| --- | --- |
| Hands / feet | filter **both** predictions and ground truth to the two hand (or foot) limbs, then score as above |
| Route | macro average over the 11 videos of one route |
| Occluded / visible | frame recall: share of ground-truth contact frames inside (resp. outside) the event's `framesOccluded` ranges that are covered by any prediction with the same limb and hold |
| Climber experience | group videos by `For how long have you been climbing?` in `participant_form_data.csv` (4 categories); report group averages only, never per person. A category with fewer than 2 participants is merged with the neighbouring one (only 1 participant answered `less than 1 year`, so it is reported together with `1-2 years`; `configs/eval.yaml` → `experience.min_participants`) |

### 5.5 Tuning and splits

- Leave-one-participant-out: 10 folds, `p2a` + `p2b` held out together.
- Hyperparameters and thresholds are chosen **on the training participants of each fold only**, then
  applied to the held-out participant; reported numbers use only held-out predictions.
- Report the version folders used (`configs/paths.yaml` → `versions`).

### 5.6 Comparing with the paper

The Way Up reports "accuracy" for its ViTPose baseline (~86.6% at tIoU > 0, ~69% at tIoU > 0.5) with
a different definition than our F1; quote it as context, not as a like-for-like number.

## 6. 3D limb-to-hold distances — FIXED format, FLEXIBLE method (3D line)

The only Track 3 output other lines read. Raw WHAM files stay inside the 3D line (`data/interim/wham/`,
keys documented in `external/wham/README.md`).

- Files: `data/processed/distance3d/<name>_<YYYY-MM-DD>/<video_id>.npz` + `MANIFEST.md`; when ready, set
  `versions.distance3d` in `configs/paths.yaml`. Read with `holdon.data.external.load_distance3d`.

| Key | dtype, shape | Content |
| --- | --- | --- |
| `dist` | float32 (T, 4, H) | distance in **metres** from limb `l` to hold `h` in frame `t`; NaN = unknown; ≥ 0 |
| `limbs` | str (4,) | exactly `holdon.events.LIMBS` |
| `hold_ids` | str (H,) | every hold of the route, in `routeAnnotation.json` order (`"0"` … `"H-1"`) |
| `video_id` | str | e.g. `p1_green` |
| `method` | str | `"3d"` (WHAM body + wall pose) or `"2.5d"` (fallback: distance in the wall plane) |
| `format_version` | int32 | `1` |

- **Fixed:** T equals the number of frames of the processed video (row `t` = frame `t`, same as the
  pose files); metres (the bolt-hole wall coordinates are very likely cm, see dataset_schema.md: check
  against the hold spacing, then divide by 100); 0 when touching or inside.
- **Flexible (record in MANIFEST):** which body point represents each limb (e.g. SMPL wrist/hand joint or
  the closest hand vertices), how a hold is modelled (its box mapped to the wall plane via the homography
  is the default), the focal-length estimate, how WHAM's depth is anchored to the wall
  (`configs/track3.yaml` → `depth_anchor`; pelvis 0.20 m in front of the wall), any smoothing.
- Track 3's own events: `holdon.models.rules.track3_events(d, cfg, fps)` (the Track 1 rule,
  `events_from_distances` per limb, in metres) with `configs/track3.yaml`; LOPO-tuned by `scripts/run_track3.py`.

## 6a. Kilter clips (cross-dataset test) — FIXED (2D line)

Every track runs unchanged on the Kilter clips (`kilter.zip`, installed to `data/raw/kilter/`; details in
[dataset_schema.md](dataset_schema.md) "Kilter"). Differences from The Way Up:

| Thing | Kilter |
| --- | --- |
| Video id | the manifest `clip_id` of a climb, e.g. `k07_c2_r3`; skip rows with `exclude = yes` (`kilter.read_manifest`) |
| Frames / pixels | processed `clips/{clip_id}.mp4`, 25 fps, **1080×1920** portrait |
| Holds | `annotations/{route}_routeAnnotation.json` (`wayup.load_holds`); extra keys `role`, `panel` (`main` / `kicker`) |
| Wall | two planes: `{route}_bolt_holes.json` (main panel, 15° overhang) and `{route}_kicker_bolt_holes.json` (fixed kicker), each `wayup.load_wall_reference`; image px → plane **cm**, y up, origin at the plane's bottom-left; sizes in `configs/kilter.yaml` → `board_cm`. A hold uses the plane of its `panel` |
| Ground truth | `labels/{clip_id}_holdUsage.csv` (`wayup.load_hold_usage(path, clip_id)`) |
| Clip list | `kilter.climb_clips(root, kilter_cfg)`: clip id, route, climber and the paths of video, holds and labels of every climb |
| 2D pose | `pose2d/<version>/{clip_id}.npz`, same format as §3; versions `versions.pose2d_kilter` (RTMW) and `versions.pose2d_vitpose_kilter` (ViTPose, WHAM input) in `configs/paths.yaml` |
| Camera | iPhone 15 Pro on a tripod; the files carry no focal length, so intrinsics are estimated (the known board size and the 15° panel angle can check it) |
| Splits | none: models and parameters tuned on The Way Up are applied as they are (no retuning on Kilter) |

| Camera (Track 3) | 0.8× zoom, focal **1065 px** for WHAM and both plane poses (`configs/track3.yaml` → `kilter.focal_length_px`); distance files `versions.distance3d_kilter` |

Outputs keep the formats above with the clip id as video id (e.g. `distance3d/<version>/k07_c2_r3.npz`).

## 6b. System entry point — FIXED behaviour (3D line)

`holdon.pipeline.Pipeline` runs any track on any video of either dataset: `detect(track, source)` returns
§4 events, `fit(track, exclude_participant)` the fitted model. A The Way Up video is always predicted by the
model fitted without its participant, so its events equal the track's `events_lopo.csv`; a Kilter clip by
the model fitted on all 22 videos. Which config each track runs with and which data versions each dataset
reads: `configs/pipeline.yaml`. A new track joins by adding its fit / predict case there and in
`Pipeline.fit` / `Pipeline.detect`; `scripts/compare_tracks.py` then reports it next to the others.

## 7. Track 2 features — FLEXIBLE (learning line)

Internal to the learning line. Constraints: build features only from the pose files (section 3), the
distance files (section 6) and hold boxes; one row per video frame (and limb–hold pair if needed),
aligned by frame index; store versioned tables under `data/processed/features/<name>_<date>/`.
Reusable 2D cues: `holdon.features.overlap2d` (keypoint-to-box distances), `holdon.preprocessing.smoothing`.

Choice for v1 (`holdon.features.build`, `configs/track2.yaml`): one row per candidate (frame, limb, hold),
where the candidates of a limb in a frame are the holds within `candidates.radius_px` (80 px) that are also
among its `candidates.max_per_limb` (3) nearest holds. Features are computed on the fly (about 4 s for all
22 videos), so no table is stored yet; the candidate coverage of the ground truth is written to
`results/track2/<run>/candidates.md`.

Phase 3 (`configs/track2_v2.yaml`, `configs/track2_v3.yaml`): the `distance3d` group adds, per candidate,
Track 3's limb-to-hold distance in metres (`d3`), the hold's rank among all holds by that distance
(`d3_rank`), its gap to the 3D-nearest hold (`d3_gap`), `d3_touch` (distance 0), `d3_known` and, with
`context`, rolling mean / min of `d3`. Rows are still the 2D candidates, so 3D cues change the columns,
never the rows. `build_video_table(..., dist)` takes the video's distance file; `holdon.pipeline` and
`run_track2` load it from `versions.distance3d` (`distance3d_kilter` for Kilter) when the group is on.
`model` selects the per-row classifier: `svm` (v1, v2) or `hgb` (v3, gradient-boosted trees,
`holdon.models.boosting`); both feed the same decoding and tuning.

## 8. Versioned outputs — FIXED

Every derived dataset (pose, WHAM, distances, features, checkpoints) lives in a new folder
`<name>_<YYYY-MM-DD>/` with a `MANIFEST.md` ([template](drive_manifest_template.md)), on the team Drive
under the same path as in `data/`. Never overwrite a version that is on the Drive; make a new one.
