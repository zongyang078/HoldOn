# Hold On — Final Report, learning-line sections (draft)

> **Draft for the team's final report** (learning line: Yen-Wei Lin). Sections to merge into the shared
> report: Track 2 (method, versions and results), the Track 2 ablation, the grouped analysis of all tracks,
> the failure gallery and the evaluation module. Every number comes from a table in `results/tables/`; the
> source is named next to it. All The Way Up numbers are held-out leave-one-participant-out (LOPO) predictions,
> macro-averaged over the 22 videos (939 labelled contacts, 31 of them wall pushes `w` that no track predicts).

## 1. Track 2 — learned contact classifier

Track 2 asks whether a classifier that sees several cues at once makes fewer false hand contacts than the
2D rule of Track 1, the main error of 2D methods being a hand that passes in front of a hold.

### 1.1 Method

1. **Candidates.** For every frame and limb, the holds whose box lies within 80 px of the fingertips / toes
   or of the wrist / ankle and among the 3 nearest become rows of a feature table (`holdon.features.build`).
   This keeps 91.8% of the labelled contact frames (hands 90.7%, feet 93.0%); 6.3% are lost because the
   pose is missing and 2.0% because the labelled hold is not a candidate
   ([candidate coverage](../results/tables/track2_rtmw-x-384_2026-11-18_v1_candidates.md)).
2. **Features (per row), in four switchable groups:**
   - `overlap2d`: distance of the fingertips / toes and of the wrist / ankle to the hold box, inside flags,
     the hold's distance rank, the number of holds nearby, keypoint confidences, limb and hold type;
   - `stillness`: keypoint speed in box heights per frame;
   - `context`: rolling mean and minimum of the distances and speeds over ±2, ±6 and ±12 frames;
   - `distance3d` (Phase 3): Track 3's limb-to-hold distance in metres, its rank among all holds, its gap to
     the 3D-nearest hold, touch and known flags, and their rolling mean / minimum. The rows stay the 2D
     candidates, so the 3D cues add columns, never rows.
3. **Classifier.** v1 and v2: RBF kernel approximation (Nystroem, 300 components) + linear SVM on a
   stratified subsample of 60,000 rows (`holdon.models.svm`). v3: gradient-boosted trees
   (scikit-learn `HistGradientBoostingClassifier`, 300 iterations, balanced classes, 200,000 rows;
   `holdon.models.boosting`).
4. **Decoding.** Per limb and frame the best-scoring candidate above a threshold wins; runs of the same hold
   become events, gaps up to `merge_gap_frames` are merged and events shorter than `min_duration_s` dropped
   (`holdon.models.decoding`).
5. **Protocol.** Outer LOPO over the 10 participants. Inside each outer fold the training participants are
   split into 3 groups, the classifier is refitted 3 times to get out-of-fold scores, and the decoding
   parameters are picked on those scores only (objective: mean event F1). The held-out participant is never
   seen by training or tuning (`holdon.training`, `scripts/run_track2.py`).

### 1.2 Versions

| Run | Features | Classifier | Config |
| --- | --- | --- | --- |
| v1 (Phase 2) | 2D overlap, stillness, context | SVM | `configs/track2.yaml` |
| v2 | + 3D distance | SVM | `configs/track2_v2.yaml` |
| v3 | + 3D distance | gradient-boosted trees | `configs/track2_v3.yaml` |

v3 was designed *after* the v2 error analysis (Section 4.2): the 3D distance points to the labelled hold in
most wrong-hold errors, yet the SVM did not use it. A model that can split on "3D gap to the nearest hold"
directly was the obvious next step. The choice between versions is made on the training participants only:
the inner-fold objective of every outer fold (`chosen_params.csv`), never the held-out numbers.

### 1.3 Results on The Way Up (22 videos, held-out LOPO)

P / R / **F1** ([v1](../results/tables/track2_rtmw-x-384_2026-11-18_v1.md),
[v2](../results/tables/track2_rtmw-x-384_2026-11-18_v2.md),
[v3](../results/tables/track2_rtmw-x-384_2026-11-18_v3.md)); Track 1 and Track 3 for reference:

| Run | tIoU > 0 | tIoU ≥ 0.3 | tIoU ≥ 0.5 | hands F1 | feet F1 | false hand contacts | inner objective |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Track 1 (2D rule, fingertip/toe) | 0.890 / 0.848 / **0.864** | 0.869 / 0.827 / **0.844** | 0.814 / 0.773 / **0.790** | 0.828 | 0.908 | 91 | — |
| Track 2 v1 | 0.947 / 0.887 / **0.915** | 0.928 / 0.869 / **0.896** | 0.883 / 0.828 / **0.853** | 0.899 | 0.931 | 38 | 0.889 |
| Track 2 v2 | 0.948 / 0.878 / **0.910** | 0.925 / 0.857 / **0.888** | 0.882 / 0.816 / **0.846** | 0.889 | 0.933 | 39 | 0.887 |
| Track 2 v3 | 0.957 / 0.882 / **0.917** | 0.941 / 0.867 / **0.901** | 0.904 / 0.833 / **0.866** | 0.898 | 0.938 | 32 | 0.903 |
| Track 3 (3D rule) | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | 0.799 | 0.866 | 102 | — |

False hand contacts are pooled at tIoU > 0 (481 labelled hand contacts). "Inner objective" is the mean over the
10 outer folds of the best inner-fold mean F1, computed on training participants only.

- **v2 (SVM + 3D) does not beat v1:** −0.005 F1, and its inner objective is lower too (v1 is higher in 7 of 10
  folds), so a choice made on training data alone also keeps v1 over v2.
- **v3 is the final Track 2.** Its inner objective is higher than v1's in **all 10 folds** (0.903 vs 0.889).
  Held out it gives a small gain that grows with stricter matching (+0.002 / +0.005 / +0.013 F1) and the
  fewest false hand contacts of any track (32; Track 1: 91). Hands stay at v1's level (0.898 vs 0.899);
  feet improve (0.938 vs 0.931).
- **Where v3's gain comes from:** the same trees *without* 3D features score 0.917 / 0.899 / 0.863 (inner
  objective 0.898). The trees with 3D are higher in all 10 inner folds, but the held-out difference is small.
  Wrong-hold hand false positives drop from 34 (v1) to 23 (v3) and 24 (trees without 3D), so that improvement
  is mostly due to the model and its decoding, not the 3D distances. The 3D cues help occluded foot frames
  (0.670 → 0.732).
- **Decoding:** v3's scores are log-odds; its first threshold grid (up to 0.75) was hit at the edge in 9 of
  10 folds, so the grid was widened to 3.0 (as was done twice for the merge gap of v1). The folds then pick
  1.5 or 2.0 (one fold 0.75), always 1 s minimum duration.

## 2. Ablation

**Ablation of v2 (SVM).** Each variant is retrained and its decoding re-tuned from scratch on the training participants of every fold
(`scripts/run_ablation.py`, [table](../results/tables/track2_ablation.md)); the candidates are identical,
so removing a group only removes columns.

| Variant | F1 @>0 / ≥0.3 / ≥0.5 | hands F1 | feet F1 | false hand contacts | occluded hand frames |
| --- | --- | --- | --- | --- | --- |
| all cues | 0.910 / 0.888 / 0.846 | 0.889 | 0.933 | 39 | 0.852 |
| without 2D overlap | 0.845 / 0.822 / 0.748 | 0.804 | 0.889 | 93 | 0.794 |
| without stillness | 0.913 / 0.898 / 0.855 | 0.892 | 0.936 | 33 | 0.865 |
| without temporal context | 0.905 / 0.877 / 0.830 | 0.878 | 0.935 | 45 | 0.857 |
| without 3D distance (= v1) | 0.915 / 0.896 / 0.853 | 0.899 | 0.931 | 38 | 0.872 |
| 3D distance only (+ context) | 0.835 / 0.818 / 0.744 | 0.793 | 0.878 | 79 | 0.755 |

- **2D overlap carries the model.** Without it F1 drops by 0.066 and false hand contacts more than double
  (39 → 93).
- **Temporal context mainly sharpens the boundaries:** −0.005 at tIoU > 0 but −0.016 at tIoU ≥ 0.5.
- **Stillness and 3D distance add nothing on top of the rest for the SVM** (removing them changes F1 by
  +0.003 and +0.005, within fold noise); the rolling 2D distances seem to carry most of the same information.
- **3D distance alone is a real signal but a weaker one:** learned on 3D cues only, Track 2 reaches F1 0.835,
  the level of the hand-tuned Track 3 rule on the same distances (0.831). It does find more occluded foot
  frames (0.858 vs 0.732), which is where 3D should help.

**Ablation of v3 (boosted trees)** ([table](../results/tables/track2_v3_ablation.md)):

| Variant | F1 @>0 / ≥0.3 / ≥0.5 | hands F1 | feet F1 | false hand contacts | occluded foot frames | inner objective |
| --- | --- | --- | --- | --- | --- | --- |
| all cues (v3) | 0.917 / 0.901 / 0.866 | 0.898 | 0.938 | 32 | 0.732 | 0.903 |
| without 2D overlap | 0.840 / 0.816 / 0.760 | 0.809 | 0.871 | 87 | 0.859 | 0.815 |
| without stillness | 0.921 / 0.914 / 0.876 | 0.904 | 0.939 | 23 | 0.715 | 0.904 |
| without temporal context | 0.919 / 0.902 / 0.857 | 0.900 | 0.941 | 31 | 0.771 | 0.896 |
| without 3D distance | 0.917 / 0.899 / 0.863 | 0.906 | 0.929 | 33 | 0.670 | 0.898 |
| 3D distance only (+ context) | 0.836 / 0.815 / 0.751 | 0.793 | 0.881 | 86 | 0.858 | 0.811 |

The picture is the same as for the SVM: 2D overlap is essential, 3D alone is at Track 3's level. Removing
stillness gives the best held-out numbers (0.921 / 0.914 / 0.876), but on the training participants it is a
tie with v3 (inner objective 0.904 vs 0.903, higher in 6 of 10 folds). Picking it now would be a choice made
on the test numbers, so v3 keeps all four groups and this variant is reported, not adopted.

## 3. Grouped analysis of all tracks

`scripts/grouped_analysis.py` ([table](../results/tables/grouped_analysis.md)) applies the same groups to every
track's held-out events: Track 1 (2D rule, RTMW fingertip/toe), Track 2 v1–v3 and Track 3 (3D rule).

**Hands vs feet (F1 at tIoU > 0 / ≥ 0.5).** Track 2 is the best track for both: hands 0.898 / 0.829 (v3)
against 0.828 / 0.719 for Track 1 and 0.799 / 0.675 for Track 3; feet 0.938 / 0.907 against 0.908 / 0.874 and
0.866 / 0.793.

**Occluded vs visible contact frames (frame recall, hands 34,313 occluded / 33,015 visible frames; feet 990 /
56,476):**

| Track | hands occluded | hands visible | feet occluded | feet visible |
| --- | --- | --- | --- | --- |
| Track 1 | 0.779 | 0.869 | 0.845 | 0.925 |
| Track 2 v1 | 0.872 | 0.885 | 0.734 | 0.919 |
| Track 2 v3 | 0.862 | 0.896 | 0.732 | 0.910 |
| Track 3 | 0.820 | 0.864 | 0.915 | 0.864 |

Track 2 nearly closes the occlusion gap for hands (−0.013 for v1 vs −0.090 for Track 1): the rolling context
carries a contact through frames where the hand is hidden. Occluded feet are rare in The Way Up and Track 2 is
weaker there than both rules; Track 3, which keeps a whole 3D body, is best (0.915).

**Route (F1 at tIoU > 0).** The orange route has more, smaller and closer holds. Both rules lose there (Track 1
0.884 → 0.845, Track 3 0.863 → 0.800); Track 2 does not (v3: green 0.910, orange 0.923).

**Climbing experience (F1 at tIoU > 0, group averages only).** Groups: less than 2 years (6 participants,
12 videos), 5–10 years (2, 4), more than 10 years (2, 6). Track 2 v3: 0.913 / 0.925 / 0.918; Track 1:
0.864 / 0.885 / 0.851. No track degrades on the less experienced climbers; the groups are too small to say
more.

**Hand errors by kind (tIoU > 0):**

| Track | FP: no labelled contact | FP: another hold | FP: split | FN: nothing predicted | FN: another hold | FN: merged | FN: under 1 s | FN: wall push |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Track 1 | 4 | 74 | 13 | 25 | 18 | 5 | 28 | 4 |
| Track 2 v1 | 1 | 34 | 3 | 11 | 5 | 13 | 26 | 4 |
| Track 2 v3 | 3 | 23 | 6 | 14 | 6 | 14 | 28 | 4 |
| Track 3 | 4 | 92 | 6 | 18 | 31 | 14 | 27 | 4 |

Every track's false hand contacts are mostly a neighbouring hold while the hand holds another one; Track 2
cuts these from 74 (Track 1) to 34 (v1) and 23 (v3). Short contacts (under 1 s) are the largest group of
missed hand contacts for every track.

## 4. Failure analysis

### 4.1 Error kinds

`holdon.evaluation.failures` sorts every unmatched event at tIoU > 0. A false positive (FP) is *extra* (no
labelled contact of this limb overlaps it), *wrong hold* (the limb is labelled on another hold) or *split*
(one labelled contact reported in pieces). A false negative (FN) is *missed* (nothing predicted for the limb),
*wrong hold*, *merged* (absorbed into a neighbouring prediction on the same hold), *short* (under 1 s) or a
*wall push*. Hand errors of Track 2 v1 ([failures](../results/tables/track2_v1_failures.md)):

| | extra | wrong hold | split | | missed | wrong hold | merged | short | wall push |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP | 1 | 34 | 3 | **FN** | 11 | 5 | 13 | 26 | 4 |

The pass-in-front error that motivated Track 2 is nearly gone: 1 hand contact without any labelled contact
(Track 1: 4 extra, but 74 on a wrong hold and 13 split). What remains is **neighbouring-hold confusion** (34
FP) and **short contacts** (26 FN, below the 1 s minimum duration). The 11 missed hand contacts are mostly
hidden: median 82% of their frames are occluded.

### 4.2 Would 3D distance fix the wrong-hold errors?

For each wrong-hold error the share of its frames in which Track 3's 3D distance puts the limb closer to the
labelled hold than to the predicted one: in **22 of 34** hand FPs the 3D distance prefers the labelled hold
in most frames (median share 0.82), and the labelled hold is a candidate in 29 of 34. So the information to
correct many of these errors exists in the feature table. The SVM in v2 does not exploit it (still 34 wrong-hold
hand FPs), which motivated v3.

### 4.3 Gallery

![Track 2 v1 failure gallery](../results/figures/track2_v1_failure_gallery.png)

`scripts/make_failure_gallery.py`, eight cases (orange box: labelled hold, magenta: predicted hold, red dots:
fingertips):

- **Extra (1, p8_green, left hand, 0.2–1.6 s):** before the climb starts the hand hangs in front of the low
  hold 1 — the classic pass-in-front case, and the only one left for hands.
- **Extra feet (2, 3):** a foot hovering just below or beside a hold while the climber moves.
- **Wrong hold (4, 5; p6_green and p7_green, right hand on hold 13, predicted 11):** the hand is hidden
  behind the body and fingertip keypoints land on the hold below — the same hold pair for two participants.
- **Missed (6, p2a_green, left hand):** the hand is hidden for 92% of the contact.
- **Missed (7, p5_green, left hand, high on the wall):** the 2D pose has locked onto a person at the bottom of
  the frame, so no candidate is near the hold.
- **FN on another hold (8, p5_green):** hand hidden for 93% of the contact; the neighbouring hold wins.

Foot errors are rarer (12 FP); most missed foot contacts are wall pushes (27 of 49 foot FN).

## 5. Kilter (cross-dataset test)

Track 2 is fitted on all 22 The Way Up videos, its decoding tuned there, and applied unchanged to the 14 Kilter
climbs (222 labelled contacts including 18 wall pushes; `holdon.pipeline`, `scripts/compare_tracks.py`).

| Run | tIoU > 0 | tIoU ≥ 0.3 | tIoU ≥ 0.5 | hands F1 | feet F1 | false hand contacts | occluded foot frames |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Track 1 (fingertip/toe) | 0.941 / 0.838 / **0.883** | 0.929 / 0.826 / **0.871** | 0.919 / 0.814 / **0.860** | 0.900 | 0.878 | 7 | 0.844 |
| Track 2 v1 | 0.970 / 0.870 / **0.915** | 0.970 / 0.870 / **0.915** | 0.934 / 0.839 / **0.882** | 0.958 | 0.874 | 1 | 0.521 |
| Track 2 v2 | 0.955 / 0.881 / **0.914** | 0.955 / 0.881 / **0.914** | 0.934 / 0.863 / **0.895** | 0.963 | 0.864 | 2 | 0.721 |
| Track 2 v3 | 0.978 / 0.874 / **0.920** | 0.978 / 0.874 / **0.920** | 0.951 / 0.849 / **0.895** | 0.963 | 0.880 | 1 | 0.461 |
| Track 3 | 0.908 / 0.853 / **0.877** | 0.901 / 0.846 / **0.869** | 0.868 / 0.817 / **0.839** | 0.924 | 0.839 | 5 | 0.745 |

Sources: [track comparison](../results/tables/track_comparison.md) (Tracks 1, 2 v1, 3) and
[Track 2 on Kilter](../results/tables/track2_kilter.md) (v2, v3). All Track 2 versions transfer without
loss (Kilter F1 ≥ their The Way Up F1) and stay the best track on Kilter; v3 is the best at tIoU > 0 and,
with v2, at tIoU ≥ 0.5. Kilter recall cannot exceed ~0.92 because its 18 wall pushes are never predicted.

**Occluded feet.** Track 2 v1 recalls only 0.521 of the occluded Kilter foot frames (Track 1: 0.844), yet
finds every one of those contacts. Only 15 Kilter foot contacts have occluded frames (831 frames); 12 are on
the first foot holds of the route and 10 are hidden from the moment the foot lands. All the missed frames lie
*before* the predicted start: Track 2 begins the contact once the foot becomes visible (`k07_c2_r3`: hidden
frames 27–96, predicted start 95). The Way Up has few such examples to learn from (990 occluded of 57,466 foot
contact frames), so a low-confidence foot keypoint reads as "no contact". With the SVM the 3D cues recover part of
it (v2: 0.721); v3 decodes with a higher score threshold and starts these contacts even later (0.461). The
cost is tIoU, not found contacts.

## 6. Evaluation module and tests

`holdon.evaluation` is the scoring used by every track: greedy one-to-one matching of events with the same limb
and hold at a tIoU threshold, precision / recall / F1 per video and macro average (`evaluate`), breakdowns by
hands / feet, route, occluded vs visible contact frames and climbing experience (group averages only, groups
of at least two participants), the Markdown reports, the ablation summary (`ablation`) and the error kinds
(`failures`). Tests in `tests/evaluation/` cover matching edge cases, every breakdown, the report tables, the
ablation variants and each error kind; `tests/features/` and `tests/training/` cover the 3D features
(including holds missing from the distance file) and both classifiers. The suite runs in a few seconds
without data (`pytest`, 164 tests).

## 7. Limitations and future work (learning line)

- **Neighbouring holds** remain the main error of every track. A model over a limb's whole candidate set
  (choose one of k holds) rather than independent rows could use the 3D gap more directly.
- **Short contacts:** the inner folds pick a 1 s minimum duration (v1: 9 of 10 folds), which drops 26 short
  hand contacts; The Way Up's own rule is 0.5 s. Contacts this short need a different decoder (for example
  a lower threshold for short events), not just a smaller minimum.
- **Small data:** 10 participants, 22 videos. Differences of ±0.005 F1 between variants are within fold
  noise; the ablation ranks groups, it does not measure them precisely.
- **Candidates are 2D:** 6.3% of contact frames have no pose and cannot be predicted at all; 3D distances could
  add candidates when the 2D pose is lost.
- **Experience groups** are small (2–6 participants); only group averages are reported, and they are
  descriptive.
- **Sequence models** (GRU / 1D-CNN in the original plan) were not built; the rolling context features and
  boosted trees were enough to show where the remaining errors are.

## 8. Contributions (learning line, Yen-Wei Lin)

Evaluation module (matching, metrics, breakdowns, reports, error kinds) and its tests; Track 2 v1 (candidates,
2D features, SVM, nested LOPO tuning); Phase 3: 3D distance features, Track 2 v2 and v3 (boosted trees), the
ablation runner and table, the grouped analysis of all tracks, the failure gallery and the 3D diagnostic of
wrong-hold errors, the Kilter occluded-feet analysis; Track 2 sections of the reports and slides. Details per
phase: [contributions.md](contributions.md).

## References

- A. Maschek, D. C. Schedl. *The Way Up: A Dataset for Hold Usage Detection in Sport Climbing.* CVPR
  Workshops 2025.
- A. Rahimi, B. Recht. *Random Features for Large-Scale Kernel Machines.* NeurIPS 2007; C. Williams,
  M. Seeger. *Using the Nyström Method to Speed Up Kernel Machines.* NeurIPS 2001.
- G. Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017 (the histogram
  method behind scikit-learn's `HistGradientBoostingClassifier`).
- S. Shin, J. Kim, E. Halilaj, M. J. Black. *WHAM: Reconstructing World-grounded Humans with Accurate 3D
  Motion.* CVPR 2024 (source of the 3D distances).
