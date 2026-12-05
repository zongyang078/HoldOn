# Hold On — Final Report, 3D line sections (draft)

> **Draft for the team's final report** (3D line: Jinghong Yang). Sections to merge into the shared report:
> Track 3 (method and results), the Kilter cross-dataset test of Track 3, system integration, the three-track
> comparison and the demo video. Every number comes from a table in `results/tables/`; the source is named
> next to it. The 2D-line and learning-line sections are not covered here.

## 1. Track 3 — 3D pipeline

Track 3 asks whether a 3D body model can tell a hand *on* a hold from a hand *in front of* it, the main
error of 2D methods. For every frame it measures, in metres, how far each hand and foot is from each hold,
and applies the same threshold-plus-duration rule as Track 1 to those distances.

### 1.1 Method

1. **3D body (WHAM).** WHAM [Shin et al., CVPR 2024] estimates an SMPL body per frame. Its own tracker loses
   the climber high on the wall, so `external/wham/run_wham.py` feeds it the climber keypoints and boxes of
   the 2D line (ViTPose++-H) and keeps the rest of WHAM unchanged (HMR2 features, static camera, no SMPLify).
   On all 22 The Way Up videos WHAM returns a body in 95.2% of frames (median video 97.8%, lowest 76.0%).
   WHAM runs in Colab (`external/wham/wham_colab.ipynb`; 4–8 min per video on a T4).
2. **Wall pose.** The four bolt holes of each video give a homography from image pixels to wall centimetres.
   20 of the 22 annotation files list the two top bolt holes in swapped order; after repairing it, one
   focal length fits all videos: **590 px**, median bolt-hole error 0.86 px (WHAM's default 1469 px:
   ~10 px; [wall pose](../results/tables/track3_wall_pose.md)). WHAM runs with the same focal length, so body
   and wall share one camera. Holds mapped onto the wall measure 10 × 9 cm (median), a plausible size.
3. **Depth anchoring.** WHAM's absolute depth places the body 0.3–0.6 m *behind* the wall plane. With the
   camera below the climber, this error moves every limb up the wall, so the nearest hold was almost always
   the one above the touched hold (Phase 2). Each frame's body is therefore scaled about the camera centre,
   which keeps every 2D projection and changes only depth, so that the pelvis lies a fixed offset in front
   of the wall. Leave-one-participant-out (LOPO) choice of the offset picks **0.20 m in every fold**; the
   labelled hold becomes the nearest hold in 88.4% of labelled contact frames instead of 11–30%, and the
   held-out frame-level F1 rises from 0.17 (WHAM depth) to **0.81**, above the 2.5D in-plane fallback (0.75)
   and a label-free limb anchor (0.77) ([depth anchoring](../results/tables/track3_depth_anchor.md)).
4. **Limb-to-hold distance.** For each limb, the smallest distance from its SMPL contact vertices (palm and
   fingers; sole, heel and toes) to each hold box on the wall plane; vertices behind the wall count as on
   it. Output: one distance file per video, the shared format of `docs/interfaces.md` §6 (also an input of
   Track 2).
5. **Contact rule.** A limb is on its nearest hold while that distance is below a threshold; runs separated
   by short gaps are merged and runs shorter than a minimum duration dropped (`holdon.models.rules.track3_events`).
   Threshold, minimum duration, gap and an optional temporal median filter are tuned with the same LOPO
   protocol as Track 1 (grid of 300 settings). Every fold chooses a 2.0 s minimum duration, and 7 of 10
   choose exactly **0.11 m, 2.0 s, 60-frame gap, no smoothing**
   ([chosen values](../results/tables/track3_wham3d_2026-12-03_rule.md)).

### 1.2 Results on The Way Up (22 videos, held-out LOPO)

| | P / R / F1 @ tIoU > 0 | @ ≥ 0.3 | @ ≥ 0.5 |
| --- | --- | --- | --- |
| all limbs | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** |
| hands | 0.804 / 0.804 / **0.799** | 0.767 / 0.766 / **0.762** | 0.679 / 0.678 / **0.675** |
| feet | 0.905 / 0.841 / **0.866** | 0.896 / 0.833 / **0.858** | 0.831 / 0.767 / **0.793** |

Source: [track3 rule](../results/tables/track3_wham3d_2026-12-03_rule.md). The untuned default (5 cm,
0.5 s) reaches F1 0.666, so tuning matters mostly for precision (0.548 → 0.850).

- **Occlusion.** Track 3 recalls occluded hand frames at 0.820 (visible 0.864); Track 1 recalls 0.779.
- **What goes wrong** (unmatched events at tIoU ≥ 0.5, [errors](../results/tables/track3_wham3d_2026-12-03_rule_errors.md)):
  of 238 false positives, 124 are on a *neighbouring* hold and 104 on the right hold with the timing off;
  only **10** occur while the limb touches nothing. Of 264 false negatives, 117 are timing errors, 53 are
  more than the threshold away, 43 have another hold predicted, 20 have no WHAM body and 31 are wall pushes
  (`w`), which no track predicts.
- **Hold density.** The orange route is harder (F1 0.800 vs 0.863 on green). It has more and closer holds
  (31 vs 22 per video; nearest other hold 51 vs 74 px), and 96 of the 124 wrong-hold false positives are on
  it: a few centimetres of 3D error lands on the neighbour.

So the 3D distance does remove the "hand in front of a hold, touching nothing" case, but its centimetre-level
error confuses adjacent holds, which costs more than it saves on The Way Up.

## 2. Track 3 on Kilter (cross-dataset test)

The 14 Kilter climbs (6 climbers, 6 routes, 222 labelled contacts) are filmed with another camera on another
wall. Nothing is tuned on Kilter: the rule uses the config that the grid picks on **all** 22 The Way Up videos
(0.11 m, 2.0 s, 60 frames).

- **Two planes.** The board is an adjustable main panel hinged on a fixed kicker. Each plane gets its own
  pose from its four corners, and each hold is measured on its own plane (`holdon.features.kilter3d`,
  `compute_distance3d_planes`).
- **Focal length.** The board is filmed almost head-on, so its corners cannot separate focal length from
  distance (corner error 140.6 px² at 500 px vs 160.8 px² at 2200 px). We use the lens instead: iPhone 15 Pro
  at 0.8× zoom, **1065 px**. The corners confirm it through the camera distance they imply: 4.2 m at 1065 px,
  matching the recorded 3–4 m, against 5.7 m at the 1× camera's 1450 px
  ([board pose](../results/tables/track3_kilter_wall_pose.md)). WHAM covers 99.8% of Kilter frames.
- **Results** ([track3 kilter](../results/tables/track3_wham3d-kilter-f1065_2026-12-05_rule.md)):

| | P / R / F1 @ tIoU > 0 | @ ≥ 0.3 | @ ≥ 0.5 |
| --- | --- | --- | --- |
| all limbs | 0.908 / 0.853 / **0.877** | 0.901 / 0.846 / **0.869** | 0.868 / 0.817 / **0.839** |
| hands | 0.949 / 0.908 / **0.924** | 0.940 / 0.900 / **0.915** | 0.932 / 0.892 / **0.907** |
| feet | 0.884 / 0.813 / **0.839** | 0.878 / 0.808 / **0.833** | 0.821 / 0.758 / **0.781** |

- Track 3 transfers without loss (F1 0.877 vs 0.831 LOPO on The Way Up) and nearly closes the gap to
  Track 1 (0.883). As for Track 1, this shows no loss on new data rather than better generalization:
  Kilter routes are easier and its holds are larger in pixels.
- **Hidden hands do not hurt it:** occluded hand frames are recalled at **0.980** (visible 0.972), against
  0.711 for Track 1.
- Feet are the weak side (F1 0.839, occluded foot frames 0.745). Of 29 false positives at tIoU ≥ 0.5, 19
  pick a neighbouring hold and none fires on an empty limb.
- **Sensitivity:** a first run with the wrong 1450 px focal length gave F1 0.871 / 0.864 / 0.844, within
  ±0.006, so the result does not hinge on the exact value.

## 3. System integration

`holdon.pipeline` runs any track on any video of either dataset through one interface: *fit* on The Way Up,
then *predict* a video. A The Way Up video is predicted by the model fitted without its participant (one LOPO
fold); a Kilter clip by the model fitted on all 22 videos. `configs/pipeline.yaml` names each track's config
and the data versions per dataset.

- `scripts/detect_contacts.py --video <id>`: every track's contact events for one video, with P / R / F1 when
  the video is labelled.
- `scripts/compare_tracks.py`: all tracks on both datasets in one table
  ([track comparison](../results/tables/track_comparison.md)), ~20 min on a CPU.
- **Check.** On The Way Up the pipeline reproduces the held-out events of each track's own script exactly
  (Track 1: 905 events, Track 2: 881, Track 3: 914; Track 2 scores differ by at most 2·10⁻¹⁶), and on Kilter
  those of the Track 1 and Track 3 cross-dataset scripts (198 and 207 events).
- Track 2 needed one change: its training loop now calls `fit_track2` / `predict_track2`, the same
  computation, so a model can be fitted once and applied to any video. This gave Track 2's first Kilter run.

## 4. Three-track comparison

Macro F1 at tIoU > 0 / ≥ 0.3 / ≥ 0.5, from [track comparison](../results/tables/track_comparison.md):

| Track | The Way Up (LOPO) | Kilter (nothing retuned) |
| --- | --- | --- |
| 1 — 2D rule (RTMW fingertip/toe) | 0.864 / 0.844 / 0.790 | 0.883 / 0.871 / 0.860 |
| 2 v1 — SVM on 2D cues | **0.915 / 0.896 / 0.853** | **0.915 / 0.915 / 0.882** |
| 3 — 3D distance rule | 0.831 / 0.807 / 0.729 | 0.877 / 0.869 / 0.839 |

Hand contacts (tIoU > 0) and occluded hand frames:

| Track | false hand contacts, The Way Up | correct, The Way Up (of 481) | occluded hand frame recall, The Way Up / Kilter |
| --- | --- | --- | --- |
| 1 | 91 | 401 | 0.779 / 0.711 |
| 2 v1 | **38** | **422** | **0.872** / 0.812 |
| 3 | 102 | 387 | 0.820 / **0.980** |

On the research question (fewer false hand contacts): the temporal cues of Track 2 cut them most. The 3D
distance of Track 3 is the most robust when the hand is hidden, clearly so on Kilter, but on the dense
The Way Up routes its depth error swaps neighbouring holds, so it does not reduce false contacts. Feeding
Track 3's distances to Track 2 as features (learning line) is the natural way to combine the two.

## 5. Visualizations and demo video

- **Timelines** (`holdon.visualization.timeline.plot_tracks_timeline`): per limb, the labelled contacts and
  one row per track, hold ids on the bars, false contacts outlined in red
  ([p6 orange](../results/figures/timeline_p6_orange.png), [p5 orange](../results/figures/timeline_p5_orange.png),
  [Kilter k09](../results/figures/timeline_k09_c5_r3.png)).
- **Overlay clips** (`scripts/make_demo.py`, 1920×1080): the video with the labelled holds (orange) and each
  track's holds (Track 1 magenta, Track 2 blue, Track 3 green), a table per limb with Track 3's 3D distance,
  and the timeline with a moving cursor.
- **Demo video** (`scripts/assemble_demo.py`, `configs/demo.yaml`, 95 s, on the Drive as `deliverables/demo/HoldOn_Demo.mp4`): title card; a dense-route
  clip where Tracks 1 and 3 report false hand contacts and Track 2 avoids most (p5 orange, 37–57 s); an
  occluded hand that Track 3 keeps on its hold while Track 1 loses it (p6 orange, 50–70 s); our own phone video (Kilter k09,
  0–20 s); results card. The clips were chosen from the events: the windows with the most Track 1 false hand
  contacts that Track 2 avoids, and the most occluded hand frames that Track 3 recalls and Track 1 misses. Each clip freezes for 2 s at one such moment, with a caption naming
  the labelled hold and each track's hold (checked against the labels and events at that frame).

## 6. Limitations and future work (3D line)

- **Intrinsics are estimated:** one focal length fitted to the bolt holes for The Way Up, the lens value for
  Kilter. A per-video calibration would remove one error source.
- **Depth is anchored, not measured:** the pelvis is assumed 0.20 m from the wall in every frame. It was
  chosen on The Way Up and holds on the 15° Kilter board; steep overhangs and climbers leaning far out are
  untested.
- **Neighbouring holds:** 3D error of a few centimetres confuses adjacent holds (orange route). Using the
  2D fingertip position to pick among holds within the 3D threshold is an obvious next step.
- **Kilter kicker:** the fold between main panel and kicker is not visible from the head-on view (fitted
  hinge gap ~10 cm, 1–2°), so the kicker (4 holds, 6 events) is approximate.
- **Short contacts and wall pushes** are missed by every track (2.0 s minimum duration for Track 3; 31 wall
  pushes in The Way Up, 18 in Kilter).
- **Compute:** WHAM needs a GPU (Colab T4, 4–8 min per The Way Up video); everything after it runs on a CPU.

## 7. Contributions (3D line, Jinghong Yang)

WHAM runner on the 2D line's climber keypoints and its Colab notebook; wall pose with a shared focal length
and the bolt-hole order fix; depth anchoring; 3D distance files for all 22 videos and for Kilter (two planes,
focal length check); Track 3 rule with LOPO tuning and error analysis; Track 3 cross-dataset test; system
integration (`holdon.pipeline`) and the three-track comparison, including Track 2's first Kilter run;
multi-track timelines, overlay clips and the demo video; unit tests of these modules. Details per phase:
[contributions.md](contributions.md).

## References

- S. Shin, J. Kim, E. Halilaj, M. J. Black. *WHAM: Reconstructing World-grounded Humans with Accurate 3D
  Motion.* CVPR 2024.
- A. Maschek, D. C. Schedl. *The Way Up: A Dataset for Hold Usage Detection in Sport Climbing.* CVPR
  Workshops 2025.
- M. Loper et al. *SMPL: A Skinned Multi-Person Linear Model.* ACM TOG (SIGGRAPH Asia) 2015.
