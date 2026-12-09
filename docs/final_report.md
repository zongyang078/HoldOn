# Hold On: Detecting Hand and Foot Contacts with Climbing Holds from Monocular Video

CS 5330 Pattern Recognition and Computer Vision, Fall 2026 — Final Report, Team 06: Zongyang Li (2D line),
Yen-Wei Lin (learning line), Jinghong Yang (3D line).

Every number comes from a table in `results/tables/`, linked next to it; commands to regenerate each one:
[reproducing.md](reproducing.md). File formats and the evaluation rules: [interfaces.md](interfaces.md).

## Abstract

We detect which hand or foot touches which climbing hold, and when, from a single fixed camera. Three
methods are compared under one protocol: a 2D rule on whole-body keypoints (Track 1), a classifier on 2D,
stillness, temporal-context and 3D features of each candidate hold (Track 2), and a rule on limb-to-hold
distances in metres from a WHAM 3D body and the wall pose (Track 3). On The Way Up dataset (22 videos,
939 labelled contacts), evaluated leave-one-participant-out, Track 2 reaches F1 0.917 at tIoU > 0 against
0.864 for Track 1 and 0.831 for Track 3, and cuts false hand contacts from 91 to 32–38. On 14 climbs we
recorded and labelled ourselves on a Kilter board (222 contacts), every track keeps its accuracy with nothing
retuned (Track 2 F1 0.920). Temporal cues are what removes false contacts; 3D cues add little overall but
help when the limb is occluded. WHAM's absolute depth is unusable (frame F1 0.17) and Track 3 relies on an
assumed pelvis-to-wall offset. The main remaining error of every track is a neighbouring hold.

## 1. Problem and objectives

Given a monocular climbing video and the hold boxes, output **which hand or foot touches which hold, and
when**: contact events `(video, limb, hold, start frame, end frame, score)`, a timeline and an overlay video.
2D methods already find most contacts; their main error is a false contact, typically a hand in front of a
hold it does not touch. **Research question:** how far do temporal and 3D cues from monocular video reduce
false contacts, especially for hands? Three tracks are compared on the same splits with the same metrics:

*Table 1. The three tracks.*

| Track | Idea | Owner |
| --- | --- | --- |
| 1 — 2D rule | a hand / foot keypoint at a hold box for long enough is a contact | 2D line |
| 2 — learned classifier | 2D overlap, stillness, temporal context and 3D distances per candidate hold → classifier | learning line |
| 3 — 3D rule | WHAM body + wall pose → limb-to-hold distance in metres → the same rule as Track 1 | 3D line |

Objectives set in the proposal: the contact pipeline with timelines and overlays; the three-track comparison
(P / R / F1 at tIoU > 0, ≥ 0.3, ≥ 0.5); an ablation inside Track 2; grouped analysis (hands vs feet, occluded
vs visible, route, experience); a failure gallery; a generalization test on our own Kilter board recordings
with a phone-video demo. How each was met: section 8.

## 2. Data

- **The Way Up** (Maschek & Schedl, CVPR Workshops 2025): 22 videos (11 recordings × 2 routes, 10 climbers),
  720×1280, 25 fps, hold boxes, wall homographies and **939 labelled contacts**, 31 of them wall pushes (`w`,
  a foot pushing on the wall, not on a hold).
- **Kilter** (our recordings, test set only): 14 climbs by 6 climbers on 6 routes of an LED board at 15°,
  iPhone 15 Pro on a tripod, converted to 1080×1920 at 25 fps; per route a two-plane board outline (main panel
  and kicker) and hold boxes; **222 contacts** labelled in The Way Up format with our own tool (18 wall pushes).
- Contents, preprocessing (HDR→SDR, constant frame rate, trimming) and labelling conventions:
  [dataset_schema.md](dataset_schema.md); download links: [README](../README.md#data).

## 3. Evaluation protocol

Leave-one-participant-out (LOPO): 10 folds, `p2a` and `p2b` (one climber) together; every parameter or model
is chosen on the training participants only and applied to the held-out one. A prediction matches a labelled
contact of the same limb and hold if their temporal IoU (tIoU) passes the threshold (greedy, one-to-one);
precision, recall and F1 are computed per video and macro-averaged. All 939 contacts count, wall pushes
included, although no track predicts them. **Kilter is never used for tuning**: each track is fitted once on
all 22 The Way Up videos and applied unchanged. Full rules: [interfaces.md §5](interfaces.md).

**Recall ceilings (apply to every recall below).** The tuned minimum contact duration is 2 s for Tracks 1
and 3, which leaves out **137 of the 939 contacts** (14.6%; 23 of them wall pushes) on The Way Up and 34 of
222 on Kilter. Track 2 and Track 1's short-contact rule use 1 s, which leaves out 40 of 939 (Kilter 15 of
222). The 31 (Kilter 18) wall pushes are never predicted. Section 6.2 shows what the 2 s rule costs and how
to recover most of it.

## 4. Methods

Figure 1 shows the system. All tracks share the video, the hold boxes and the 2D pose, and they all write
contact events in one format that a single evaluation module scores.

![System overview](../results/figures/report_pipeline.png)

*Figure 1. System overview. Track 3's 3D limb-to-hold distances are also the 3D feature group of Track 2
(v2, v3). Made by `scripts/make_report_figures.py`.*

### 4.1 Shared 2D pose (2D line)

Whole-body pose from RTMW-x (133 keypoints incl. fingertips and toes; [rtmlib](https://github.com/Tau-J/rtmlib))
and, for comparison with the dataset paper, ViTPose++-H (17 keypoints), both on the climber box of a YOLOX
person detector (`external/pose2d/run_pose2d.py`, GPU, own environment). The climber is the person whose box
lies on the route region and is tracked over time; the first version followed the belayer when the climber
was small and high on the wall, which the route filter fixed (Figure 2). On Kilter the climber is the only
person in every frame.

![Climber selection before and after the route filter](../results/figures/pose_selection_fix.jpg)

*Figure 2. Climber selection. Left: the first version tracked the belayer (red box) while the climber was
high on the wall. Right: keeping only person boxes on the route region selects the climber.*

### 4.2 Track 1 — 2D rule (2D line)

For each limb the keypoints (fingertips / toes, or wrist / ankle) are median-smoothed and short gaps
interpolated; a frame is a contact with the nearest hold whose box lies within `distance_px`; runs of the
same hold closer than `merge_gap_frames` are merged and runs shorter than `min_duration_s` dropped
(`holdon.models.rules`). The five parameters are LOPO-tuned on a grid of 480 settings (`configs/track1.yaml`,
`scripts/tune_track1.py`); the folds pick a 2.0 s minimum duration in 10 of 10 folds. For Kilter the grid is
fitted once on all 22 videos (20 px, 2.0 s, 40-frame gap, `scripts/kilter_track1.py`).

**Kilter hold detection** (bonus): lit holds are found by LED colour (HSV threshold inside the board outline,
morphological opening and closing, connected components; `holdon.models.hold_detection`). Thresholds were set
on routes r1 and r3; on the held-out routes r2, r4–r6 precision is 0.95 and recall 0.76, with every matched
box given the right role; hand holds are found at 0.90 but the pale yellow foot LEDs only at 0.50
([table](../results/tables/kilter_hold_detection.md), Figure 3).

![Kilter hold detection on route r4](../results/figures/kilter_hold_detection_r4.jpg)

*Figure 3. Kilter hold detection on held-out route r4. Left: manual hold boxes; right: boxes found by LED
colour. Box colour gives the role (green start, blue hand, magenta finish, yellow foot); one pale foot LED
is found only as a fragment.*

### 4.3 Track 2 — learned classifier (learning line)

1. **Candidates.** Per frame and limb, the holds within 80 px of the fingertips / toes or wrist / ankle and
   among the 3 nearest; 91.8% of labelled contact frames keep their hold as a candidate (6.3% are lost to a
   missing pose; [coverage](../results/tables/track2_rtmw-x-384_2026-11-18_v1_candidates.md)).
2. **Features**, in four switchable groups (`holdon.features.build`): `overlap2d` (keypoint-to-box distances,
   inside flags, distance rank, holds nearby, confidences), `stillness` (keypoint speed in climber box heights
   per frame), `context` (rolling mean / min over ±2, ±6, ±12 frames), `distance3d` (Track 3's distance in
   metres, its rank, its gap to the 3D-nearest hold, rolling statistics).
3. **Classifier.** v1: 2D groups + SVM (Nystroem RBF approximation); v2: + 3D, SVM; v3: + 3D, gradient-boosted
   trees (scikit-learn `HistGradientBoostingClassifier`).
4. **Decoding** as in Track 1: per limb and frame the best candidate above a score threshold, merged and
   filtered by minimum duration (`holdon.models.decoding`).
5. **Nested LOPO.** Inside each outer fold the training participants are split into 3 groups to get
   out-of-fold scores, on which the decoding is tuned; the held-out participant is never seen. The version is
   also chosen on these inner folds: **v3 is the final Track 2** (higher inner objective than v1 in all 10
   folds, 0.903 vs 0.889); v2 does not beat v1. The three-track comparison was built with v1 before v3
   existed and keeps it; v3 is reported next to it everywhere, and the demo video uses it
   (`configs/pipeline_v3.yaml`).

### 4.4 Track 3 — 3D rule (3D line)

1. **3D body.** WHAM (Shin et al., CVPR 2024) estimates an SMPL body per frame, driven by the 2D line's
   ViTPose keypoints and climber boxes (its own tracker loses the climber high on the wall). It returns a body
   in 95.2% of The Way Up frames and 99.8% of Kilter frames (Colab, `external/wham/`).
2. **Wall pose.** The four bolt holes give the wall plane. 20 of the 22 annotation files list the top two bolt
   holes in swapped order; after repairing it one focal length fits all videos (590 px, median error 0.86 px;
   [wall pose](../results/tables/track3_wall_pose.md)). Kilter uses two planes (main panel and kicker) and the
   lens focal length (1065 px at 0.8× zoom), because its head-on corners cannot pin the focal length
   ([board pose](../results/tables/track3_kilter_wall_pose.md)).
3. **Depth: WHAM's absolute depth is not usable, so it is replaced by an assumption.** WHAM places the body
   0.3–0.6 m *behind* the wall; with these depths the labelled hold is the nearest hold in only 11–30% of
   contact frames and the frame-level F1 of a distance threshold is **0.17**. We did not repair WHAM's depth.
   Each frame's body is scaled about the camera centre (every 2D projection unchanged) so that the pelvis lies
   a fixed offset in front of the wall; the offset is LOPO-chosen and every fold picks **0.20 m**. This is an
   assumption about climbers, not a measurement, and it is worth only part of the gain: dropping depth
   altogether (each limb projected onto the wall, "2.5D") already reaches frame F1 **0.75**, the anchored 3D
   body **0.81** ([depth anchoring](../results/tables/track3_depth_anchor.md), Figure 4).
4. **Distance and rule.** The smallest distance from each limb's contact vertices (palm and fingers; sole, heel,
   toes) to each hold box on the wall, then Track 1's rule in metres, LOPO-tuned (300 settings; 7 of 10 folds
   pick 0.11 m, 2.0 s, 60-frame gap; [rule](../results/tables/track3_wham3d_2026-12-03_rule.md)).

![Track 3 depth anchoring](../results/figures/report_depth_anchor.png)

*Figure 4. Track 3 depth. Frame-level F1 of "the nearest hold within a threshold" (threshold chosen on the
training participants), against the assumed pelvis offset in front of the wall. WHAM's own depth reaches
0.17; removing depth altogether (2.5D) 0.75; the 0.20 m offset, chosen in every fold, 0.81.*

### 4.5 Integration and visualization (3D line)

`holdon.pipeline` runs any track on any video of either dataset through one interface (*fit* on The Way Up,
*predict* a video; a The Way Up video uses the model fitted without its participant). It reproduces each
track's own held-out events exactly. Entry points: `scripts/detect_contacts.py --video <id>` and
`scripts/compare_tracks.py` (all tracks, both datasets). Multi-track timelines show the labelled contacts and
every track per limb, false contacts outlined in red (Figure 6 in section 6.1;
[p6 orange](../results/figures/timeline_p6_orange.png): an occluded hand;
[Kilter k09](../results/figures/timeline_k09_c5_r3.png)). Overlay clips and a 50 s demo video
(`scripts/make_demo.py`, `scripts/assemble_demo.py`; [HoldOn_Demo.mp4](https://drive.google.com/file/d/1NczjOwkfhuOwAqiIr7_b5lJeel409tPa/view) on the Drive): the input
phone video, the one command, then three clips zoomed on the climber, each with a captioned pause: a hidden
hand on our Kilter board, the neighbouring-hold error and a hidden hand that only Track 3 gets right.

## 5. Results

### 5.1 Three-track comparison (the main result)

Table 2 and Figure 5 give P / R / **F1**, macro average; The Way Up held out by LOPO, Kilter with nothing
retuned ([track comparison](../results/tables/track_comparison.md), [Track 2 v3](../results/tables/track2_rtmw-x-384_2026-11-18_v3.md),
[Track 2 v3 on Kilter](../results/tables/track2_kilter.md)).

*Table 2. Three-track comparison, P / R / **F1** at three tIoU thresholds.*

| Track | The Way Up, tIoU > 0 | ≥ 0.3 | ≥ 0.5 | Kilter, tIoU > 0 | ≥ 0.3 | ≥ 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 — 2D rule (fingertip/toe) | 0.890 / 0.848 / **0.864** | 0.869 / 0.827 / **0.844** | 0.814 / 0.773 / **0.790** | 0.941 / 0.838 / **0.883** | 0.929 / 0.826 / **0.871** | 0.919 / 0.814 / **0.860** |
| 2 v1 — SVM, 2D cues | 0.947 / 0.887 / **0.915** | 0.928 / 0.869 / **0.896** | 0.883 / 0.828 / **0.853** | 0.970 / 0.870 / **0.915** | 0.970 / 0.870 / **0.915** | 0.934 / 0.839 / **0.882** |
| 2 v3 — trees, 2D + 3D cues (final) | 0.957 / 0.882 / **0.917** | 0.941 / 0.867 / **0.901** | 0.904 / 0.833 / **0.866** | 0.978 / 0.874 / **0.920** | 0.978 / 0.874 / **0.920** | 0.951 / 0.849 / **0.895** |
| 3 — 3D rule | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | 0.908 / 0.853 / **0.877** | 0.901 / 0.846 / **0.869** | 0.868 / 0.817 / **0.839** |

Recall ceilings: Tracks 1 and 3 leave out the 137 of 939 (Kilter 34 of 222) contacts shorter than 2 s,
Track 2 the 40 of 939 (15 of 222) shorter than 1 s; wall pushes are never predicted (section 3).

![Three-track comparison](../results/figures/report_track_comparison.png)

*Figure 5. Three-track comparison. (a, b) F1 at each tIoU threshold on The Way Up (held out by LOPO) and on
Kilter (nothing retuned). (c) False hand contacts on The Way Up at tIoU > 0, pooled over the 22 videos.*

*Table 3. Hand contacts (pooled, tIoU > 0) and occluded hand frames (frame recall).*

| Track | false hand contacts, The Way Up / Kilter | correct hand contacts, The Way Up (of 481) / Kilter (of 115) | occluded hand frames, The Way Up / Kilter |
| --- | --- | --- | --- |
| 1 | 91 / 7 | 401 / 102 | 0.779 / 0.711 |
| 2 v1 | 38 / 1 | 422 / 108 | **0.872** / 0.812 |
| 2 v3 | **32** / 1 | 415 / — | 0.862 / — |
| 3 | 102 / 5 | 387 / 105 | 0.820 / **0.980** |

Hands / feet F1 at tIoU > 0 on The Way Up: Track 1 0.828 / 0.908, Track 2 v1 0.899 / 0.931, v3 0.898 / 0.938,
Track 3 0.799 / 0.866 ([grouped analysis](../results/tables/grouped_analysis.md)).

- **Track 2 is the best track on both datasets** and makes the fewest false hand contacts (91 → 38 for v1,
  32 for v3) while finding more correct ones.
- **Track 3 is below Track 1 on The Way Up** but nearly level on Kilter, and it is the most robust when the
  hand is hidden (Kilter occluded hand frames 0.980 vs 0.711 for Track 1).
- **Everything transfers to Kilter without loss.** This shows no degradation on new data rather than better
  generalization: Kilter routes are easy (about V0–V1), there is one climber, and holds are larger in pixels;
  the camera, wall, resolution and climbers are all new.

### 5.2 Track 1 variants

*Table 4. Track 1 keypoint and pose-model variants.*

| Track 1 (The Way Up, F1 @>0 / ≥0.3 / ≥0.5) | all | hands | feet |
| --- | --- | --- | --- |
| RTMW fingertip/toe (reported) | 0.864 / 0.844 / 0.790 | 0.828 | 0.908 |
| RTMW wrist/ankle | 0.752 / 0.731 / 0.648 | 0.847 | 0.652 |
| ViTPose++-H wrist/ankle (the paper's setting) | 0.795 / 0.770 / 0.706 | 0.872 | 0.715 |

Toe keypoints fix the feet (F1 0.652 → 0.908); for hands the wrist is slightly better. The dataset paper
reports ~86.6% / ~69% *accuracy* (tIoU > 0 / > 0.5) for its ViTPose baseline; our closest setting reaches F1
0.795 / 0.706 — different metrics, context only. On Kilter the same pattern holds (fingertip/toe 0.883, wrist/
ankle 0.856, ViTPose 0.877), and with the detected instead of the manual hold boxes Track 1 keeps hands at
F1 0.863 (0.900 with manual boxes) but drops to 0.540 for feet, since half of the foot LEDs are not detected.
Scaling `distance_px` to Kilter's 1.9× larger pixels does not help (0.870), so the unchanged config is
reported. Tables: [fingertip/toe](../results/tables/track1_rtmw-x-384_2026-11-18_fingertip_toe.md),
[wrist/ankle](../results/tables/track1_rtmw-x-384_2026-11-18_wrist_ankle.md),
[ViTPose](../results/tables/track1_vitpose-plus-huge_2026-11-18_wrist_ankle.md),
[Kilter](../results/tables/track1_rtmw-x-384-kilter_2026-12-04_fingertip_toe.md).

## 6. Analysis

### 6.1 Do temporal and 3D cues reduce false contacts? (research question)

- **Temporal cues do.** Track 2's context features carry a contact through frames where the hand is hidden
  (occluded vs visible hand recall 0.872 vs 0.885, against 0.779 vs 0.869 for Track 1) and cut false hand
  contacts from 91 to 38. In the ablation, removing the temporal context costs most at tIoU ≥ 0.5 (−0.016
  for the SVM): it sharpens boundaries.
- **3D cues add little on top of 2D + temporal cues** ([ablation v2](../results/tables/track2_ablation.md),
  [ablation v3](../results/tables/track2_v3_ablation.md)). The SVM with 3D (v2) is slightly worse than without
  (0.910 vs 0.915); the trees with and without 3D are equal held out (0.917, 0.899 vs 0.901, 0.863 vs 0.866),
  so v3's gain over v1 comes mostly from the model. 3D alone, learned, reaches 0.835 — the level of the
  hand-tuned Track 3 rule (0.831). 2D overlap carries every model (−0.066 / −0.077 F1 without it; Figure 7).
- **3D helps where 2D is blind: occlusion.** The 3D cues raise occluded foot frames (0.670 → 0.732 for the
  trees), the Track 3 rule recalls Kilter's occluded hand frames at 0.980, and with the SVM the 3D cues lift
  Kilter's occluded foot frames from 0.521 to 0.721.
- **Why 3D does not remove more false contacts.** The "hand in front of a hold, touching nothing" case that
  motivated the project is rare once temporal cues are used (Track 2 v1: 1 such hand false contact at tIoU > 0;
  Track 3: 10 of 238 false positives at tIoU ≥ 0.5 have the limb touching nothing). The dominant error of every track is a **neighbouring
  hold** while the hand grips another one (hand false contacts on another hold: Track 1 74, Track 2 v1 34,
  v3 23, Track 3 92; [grouped analysis](../results/tables/grouped_analysis.md)). A few centimetres of 3D error
  is enough to swap adjacent holds: Track 3 loses most on the denser orange route (F1 0.800 vs 0.863 on
  green; 96 of its 124 wrong-hold false positives; [errors](../results/tables/track3_wham3d_2026-12-03_rule_errors.md)).
  Figure 6 shows this on one video of the orange route.

![Multi-track timeline of p5 orange](../results/figures/timeline_p5_orange.png)

*Figure 6. Timeline of video p5 orange: labelled contacts and every track for each limb; the number on a bar
is the hold. Red outlines mark predictions with no labelled contact on that hold; most red-outlined hand bars
of Tracks 1 and 3 overlap a labelled contact of the same hand on another hold.*

![Track 2 ablation](../results/figures/report_ablation.png)

*Figure 7. Track 2 ablation on The Way Up: change in F1 when one feature group is removed (or only the 3D
distances and their context are kept), for the SVM with 3D cues (v2, all cues 0.910) and the boosted trees
(v3, all cues 0.917). Every variant is retrained and re-tuned under nested LOPO.*

### 6.2 Short contacts and the 2 s minimum duration

The 2 s rule of Tracks 1 and 3 leaves out 137 of the 939 contacts (section 3). Sweeping the minimum duration
with the other parameters LOPO-tuned at each value ([study](../results/tables/min_duration_study.md),
Figure 8):

![Minimum-duration sweep](../results/figures/min_duration_sweep.png)

*Figure 8. Precision, recall and F1 at tIoU > 0 (LOPO) against the minimum contact duration, Track 1
(fingertip / toe) and Track 3; the other parameters are re-tuned at each value. The vertical line marks the
tuned 2 s.*


- **The F1 curve is flat** (Track 1 F1 @>0 0.844 / 0.870 / 0.864 / 0.862 at 0.5 / 1 / 2 / 2.5 s; Track 3
  0.829 / 0.829 / 0.831 / 0.821). The duration trades precision for recall: from 0.5 to 2 s Track 1's false
  hand contacts fall from 201 to 91, while recall of the labelled contacts shorter than 2 s falls from 0.84 to
  0.41. 2 s wins the tuning objective only by a small margin at tIoU ≥ 0.5.
- **It mostly suppresses neighbouring-hold flicker, not passing hands.** Of 209 false Track 1 hand contacts
  of 0.5–2 s, 185 (89%) occur while that hand is labelled on another hold; 22 touch nothing. The hand is still
  in both cases, so a stillness condition cannot separate them (median speed 0.0043 vs 0.0042 box heights per
  frame).
- **Short-contact rule (one hold per limb)** for Track 1: contacts between a short and the long minimum are
  kept unless they overlap a long contact of the same limb on another hold (`holdon.models.rules.gate_events`,
  `tune_track1.py --short-contacts`; every fold picks 2.5 s / 1.0 s, hands and feet).

*Table 5. Short-contact rule for Track 1.*

| Track 1 fingertip/toe | F1 @>0 / ≥0.3 / ≥0.5 | hands F1 | false / correct hand contacts | recall of contacts < 2 s |
| --- | --- | --- | --- | --- |
| The Way Up, plain rule | 0.864 / 0.844 / 0.790 | 0.828 | 91 / 401 | 0.41 |
| The Way Up, + short-contact rule | **0.882 / 0.847** / 0.785 | **0.849** | 103 / **427** | **0.72** |
| The Way Up, short contacts without the overlap condition | 0.868 / 0.836 / 0.779 | 0.833 | 140 / 437 | 0.74 |
| Kilter, plain rule | 0.883 / 0.871 / 0.860 | 0.900 | 7 / 102 | 0.32 |
| Kilter, + short-contact rule (tuned on The Way Up) | **0.900 / 0.885** / 0.856 | **0.932** | 12 / **111** | **0.73** |

With the rule the minimum duration of a kept contact is 1 s, which leaves out 40 of 939 contacts (Kilter 15 of
222). It finds 26 more correct hand contacts for 12 more false ones and transfers to Kilter; the overlap
condition is what makes it work (without it 37 more false hand contacts). At tIoU ≥ 0.5 F1 stays flat because
the recovered contacts have less precise boundaries. The reported Track 1 stays the plain rule so the
three-track comparison is unchanged ([tables](../results/tables/track1_rtmw-x-384_2026-11-18_fingertip_toe_short.md),
[Kilter](../results/tables/track1_rtmw-x-384-kilter_2026-12-04_fingertip_toe_short.md)).

### 6.3 Grouped analysis

From [grouped analysis](../results/tables/grouped_analysis.md) (all tracks, The Way Up, F1 at tIoU > 0):

- **Hands vs feet:** feet are easier for every track; Track 2 is best for both (v3 hands 0.898, feet 0.938).
- **Occlusion:** occluded feet are rare in The Way Up (990 of 57,466 foot contact frames); Track 3, which keeps
  a whole 3D body, is best there (0.915; Track 2 v3 0.732).
- **Route:** both rules lose on the denser orange route (Track 1 0.884 → 0.845, Track 3 0.863 → 0.800);
  Track 2 does not (v3 0.910 green, 0.923 orange).
- **Climbing experience** (group averages only; 6 / 2 / 2 participants): no track degrades on less
  experienced climbers (Track 2 v3 0.913 / 0.925 / 0.918); the groups are too small for more.

### 6.4 Failure analysis

[Failures](../results/tables/track2_v1_failures.md) and the gallery in Figure 9
(`scripts/make_failure_gallery.py`): Track 2 v1's remaining hand errors are neighbouring holds (34 false
contacts; in 22 of them Track 3's distance prefers the labelled hold, the motivation for v3) and short contacts
(26 missed under 1 s). Missed hand contacts are mostly hidden (median 82% of their frames occluded); one is a
pose that locked onto a person at the bottom of the frame. On Kilter, Track 2 starts occluded foot contacts
late, when the foot becomes visible (every such contact is found; the cost is in tIoU).

![Track 2 v1 failure gallery](../results/figures/track2_v1_failure_gallery.png)

*Figure 9. Failure cases of Track 2 v1 on The Way Up, one frame from the middle of each error. Orange:
labelled hold; magenta: predicted hold; red: the limb's fingertip or toe keypoints. Cases 1–5: false
contacts (no labelled contact of the limb, or labelled on another hold); cases 6–8: missed contacts, the
hand hidden in 78–93% of their frames.*

## 7. Strengths, limitations and improvements

**Strengths.** One evaluation protocol for all tracks with strict LOPO (no parameter or version chosen on
held-out data), a second dataset recorded and labelled by us on which nothing is tuned, reproducible scripts
and versioned derived data, and a single interface (`holdon.pipeline`) that runs every track on any video.

**Limitations** (details: [known_issues.md](known_issues.md)):

- **Neighbouring holds** are the main remaining error of every track; 3D estimates are not accurate enough to
  separate holds a few centimetres apart.
- **WHAM's absolute depth is unusable;** Track 3 relies on the pelvis-0.20 m assumption, chosen on The Way Up
  and holding on the 15° Kilter board, untested on steep overhangs. Intrinsics are estimated (one focal length
  for The Way Up, the lens value for Kilter).
- **Short contacts and wall pushes:** see the recall ceilings in section 3; no track predicts wall pushes.
- **Small data:** 10 participants and 22 videos; differences of about ±0.005 F1 are within fold noise.
  Kilter is a narrow test (one camera, one angle, easy routes, 6 climbers).
- **Hold boxes are given** except in the Kilter detection test, where pale foot LEDs are missed.

**Improvements**, roughly in order of expected gain:

1. **Neighbouring holds:** choose among the holds near a limb jointly (one of k), so the 3D gap to the nearest
   hold is used directly, and combine Track 3's 3D distances with the 2D fingertip position to break ties.
2. **Short contacts:** apply Track 1's short-contact rule to Tracks 2 and 3.
3. **Sequence models** (GRU / 1D-CNN) over the feature windows instead of rolling statistics, which may also
   start occluded foot contacts on time.
4. **Wall pushes** as their own class, since every one is currently missed.
5. **Hold boxes:** a learned hold detector (e.g. YOLO) instead of the HSV threshold, so that the pipeline no
   longer needs annotated boxes.
6. **Depth:** per-video camera calibration or a better body-depth estimate, to replace the pelvis-0.20 m
   assumption.
7. **Wider test data:** more cameras, steeper walls, harder routes and more climbers.

**Possible uses.** The output is a per-limb record of which hold is used and when, which can serve as:

- training feedback (the sequence of moves, how long each hold is held, novices compared with experienced climbers);
- route analysis for setters (which holds are used, and how);
- automatic logging of climbs on LED boards from a phone video, together with the hold detector;
- a starting point for other person–object contact tasks: the evaluation module and the shared event format
  can compare new methods under the same protocol.

## 8. Outcome against the original objectives

*Table 6. Outcome against the objectives of the proposal.*

| Objective (proposal) | Outcome |
| --- | --- |
| Contact pipeline with timelines and overlay video | Done: `holdon.pipeline`, `scripts/detect_contacts.py`, multi-track timelines, overlay clips, 50 s demo |
| Three-track comparison, P / R / F1 at three tIoU thresholds, same splits | Done on The Way Up (LOPO) and Kilter (section 5.1) |
| Research question: fewer false contacts from temporal / 3D cues | Answered: temporal cues cut false hand contacts 91 → 38; 3D cues add little overall but help under occlusion (section 6.1) |
| Track 2 ablation (remove 2D, stillness, 3D) | Done for v2 and v3 (section 6.1) |
| Grouped analysis: hands / feet, occlusion, route, experience | Done for all tracks (section 6.3) |
| Failure-case gallery | Done (section 6.4) |
| Kilter generalization test and phone-video demo | Done: 14 labelled climbs, all tracks transfer; Kilter clip in the demo |
| Fingertip/toe variant of Track 1 | Done: feet F1 0.652 → 0.908 |
| Kilter hold detection (YOLO optional) | HSV detector done; YOLO not built |
| Sequence models for Track 2 (GRU / 1D-CNN) | Not built; boosted trees on rolling features instead |
| Stretch: refine the 3D pose with confirmed contacts | Not attempted |

## 9. Response to the Phase 2 feedback

- *"Make the three-track comparison on the same splits your main goal."* It is the main result (section 5.1):
  all tracks on the same LOPO folds, the same matching and metrics, and the same Kilter test; the rest is
  reported as additions.
- *"If Track 3 still places the body behind the wall, report that honestly."* It does: WHAM's own depth puts
  the body 0.3–0.6 m behind the wall and is unusable (frame F1 0.17). We did not fix WHAM; Track 3 replaces its
  depth with an assumption (pelvis 0.20 m in front of the wall) and we report how much of the result rests on
  it, including the no-depth 2.5D variant (0.75 vs 0.81) (section 4.4).
- *"Mention that the 2 s rule leaves out 137 of the 939 contacts wherever you report recall."* Stated with
  every recall (section 3 and under each table), with the 1 s and Kilter counts. We also measured what the
  rule costs and why it is chosen, and recovered most short contacts for Track 1 (section 6.2).

## 10. Conclusion

On both datasets the learned Track 2 is the most accurate track (F1 0.917 on The Way Up, 0.920 on Kilter)
and makes the fewest false hand contacts. The answer to the research question is that temporal cues, not
3D cues, remove most false contacts: once temporal context is used, a hand in front of a hold it does not
touch is rare, and the remaining errors are neighbouring holds, which current monocular 3D estimates are not
accurate enough to separate. 3D cues are still useful when a limb is hidden. The methods transfer without
loss to a new board and camera. The 2 s minimum duration of the rules costs recall on short contacts; for
Track 1 the short-contact rule recovers most of them (26 more correct hand contacts for 12 more false ones).

## 11. Contributions

Each member owns one line and commits from their own account; per-phase details: [contributions.md](contributions.md).

- **Zongyang Li (2D line):** data (The Way Up distribution; Kilter recording, conversion, annotation and
  labelling tools, 222 labels), 2D pose export, Track 1 and its variants, Kilter cross-dataset test of Track 1,
  HSV hold detection, minimum-duration study and short-contact rule, documentation.
- **Yen-Wei Lin (learning line):** evaluation module, Track 2 v1–v3, ablation, grouped analysis, failure
  analysis and gallery.
- **Jinghong Yang (3D line):** WHAM runner, wall pose and depth anchoring, 3D distance files, Track 3 on both
  datasets, system integration, visualizations and the demo video.

## References

1. A. Maschek, D. C. Schedl. *The Way Up: A Dataset for Hold Usage Detection in Sport Climbing.* CVPR
   Workshops 2025 (arXiv 2505.12854).
2. S. Shin, J. Kim, E. Halilaj, M. J. Black. *WHAM: Reconstructing World-grounded Humans with Accurate 3D
   Motion.* CVPR 2024.
3. M. Loper et al. *SMPL: A Skinned Multi-Person Linear Model.* ACM TOG 2015.
4. T. Jiang et al. *RTMPose / RTMW* (OpenMMLab), 2023–2024; Y. Xu et al. *ViTPose++.* TPAMI 2023.
5. C. Williams, M. Seeger. *Using the Nyström Method to Speed Up Kernel Machines.* NeurIPS 2001.
6. G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017 (the histogram
   method behind `HistGradientBoostingClassifier`).
