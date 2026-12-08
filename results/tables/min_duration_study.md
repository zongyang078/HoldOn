# Minimum contact duration: what the 2 s rule costs and buys

Each row fixes `min_duration_s` and LOPO-tunes the track's other grid keys as usual (held-out predictions of all 22 The Way Up videos, macro average). *False hand contacts*: hand predictions that match no labelled contact at tIoU > 0, pooled. *Recall by duration*: share of labelled contacts (wall pushes excluded) of that length matched at tIoU > 0. Script: `scripts/min_duration_study.py`.

The 2 s minimum duration chosen for Tracks 1 and 3 leaves out 137 of the 939 labelled contacts (23 of them wall pushes, never predicted anyway; 114 of the 908 hold contacts); the recall-by-duration tables below exclude wall pushes.

## A. Track 1 (fingertip_toe): fixed minimum duration

| min duration | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | hands F1 @>0 | false hand contacts | correct hand contacts | recall of contacts < 2 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 s | 0.781 / 0.930 / **0.844** | 0.749 / 0.890 / **0.809** | 0.692 / 0.822 / **0.747** | 0.808 | 201 | 451 of 481 | 0.84 |
| 0.75 s | 0.814 / 0.923 / **0.860** | 0.781 / 0.885 / **0.825** | 0.725 / 0.822 / **0.766** | 0.827 | 163 | 445 of 481 | 0.80 |
| 1 s | 0.837 / 0.913 / **0.870** | 0.807 / 0.879 / **0.838** | 0.752 / 0.819 / **0.780** | 0.833 | 140 | 437 of 481 | 0.76 |
| 1.5 s | 0.862 / 0.872 / **0.863** | 0.835 / 0.844 / **0.836** | 0.780 / 0.786 / **0.780** | 0.820 | 120 | 413 of 481 | 0.52 |
| 2 s | 0.890 / 0.848 / **0.864** | 0.869 / 0.827 / **0.844** | 0.814 / 0.773 / **0.790** | 0.828 | 91 | 401 of 481 | 0.41 |
| 2.5 s | 0.912 / 0.822 / **0.862** | 0.890 / 0.802 / **0.840** | 0.838 / 0.753 / **0.790** | 0.829 | 71 | 389 of 481 | 0.22 |

Recall by labelled contact duration (Track 1 (fingertip_toe)):

| min duration | 0–0.5 s (n=15) | 0.5–1 s (n=23) | 1–2 s (n=76) | 2–4 s (n=252) | ≥ 4 s (n=542) |
| --- | --- | --- | --- | --- | --- |
| 0.5 s | 0.60 | 0.70 | 0.93 | 0.98 | 0.98 |
| 0.75 s | 0.40 | 0.65 | 0.92 | 0.98 | 0.97 |
| 1 s | 0.27 | 0.70 | 0.88 | 0.97 | 0.97 |
| 1.5 s | 0.13 | 0.17 | 0.70 | 0.96 | 0.96 |
| 2 s | 0.07 | 0.22 | 0.54 | 0.94 | 0.95 |
| 2.5 s | 0.13 | 0.17 | 0.25 | 0.93 | 0.95 |

## A. Track 3: fixed minimum duration

| min duration | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | hands F1 @>0 | false hand contacts | correct hand contacts | recall of contacts < 2 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 s | 0.792 / 0.882 / **0.829** | 0.751 / 0.835 / **0.785** | 0.679 / 0.753 / **0.709** | 0.803 | 143 | 415 of 481 | 0.75 |
| 0.75 s | 0.807 / 0.870 / **0.832** | 0.771 / 0.830 / **0.794** | 0.702 / 0.753 / **0.722** | 0.795 | 136 | 405 of 481 | 0.69 |
| 1 s | 0.814 / 0.857 / **0.829** | 0.781 / 0.822 / **0.796** | 0.713 / 0.748 / **0.725** | 0.789 | 134 | 399 of 481 | 0.64 |
| 1.5 s | 0.823 / 0.826 / **0.820** | 0.798 / 0.799 / **0.793** | 0.718 / 0.717 / **0.713** | 0.778 | 125 | 383 of 481 | 0.50 |
| 2 s | 0.850 / 0.821 / **0.831** | 0.826 / 0.797 / **0.807** | 0.747 / 0.719 / **0.729** | 0.799 | 102 | 387 of 481 | 0.44 |
| 2.5 s | 0.875 / 0.779 / **0.821** | 0.859 / 0.763 / **0.805** | 0.770 / 0.682 / **0.721** | 0.787 | 76 | 361 of 481 | 0.28 |

Recall by labelled contact duration (Track 3):

| min duration | 0–0.5 s (n=15) | 0.5–1 s (n=23) | 1–2 s (n=76) | 2–4 s (n=252) | ≥ 4 s (n=542) |
| --- | --- | --- | --- | --- | --- |
| 0.5 s | 0.53 | 0.57 | 0.86 | 0.90 | 0.94 |
| 0.75 s | 0.27 | 0.48 | 0.84 | 0.89 | 0.94 |
| 1 s | 0.13 | 0.48 | 0.79 | 0.89 | 0.93 |
| 1.5 s | 0.07 | 0.17 | 0.68 | 0.86 | 0.92 |
| 2 s | 0.07 | 0.22 | 0.58 | 0.87 | 0.92 |
| 2.5 s | 0.00 | 0.22 | 0.36 | 0.83 | 0.90 |

## B. Track 1 (fingertip_toe) with the short-contact rule (LOPO-tuned)

Grid: `configs/track1.yaml` `tuning.grid` (+ `min_score`) plus `tuning.short_contacts_grid` and the variant's fixed settings. *One hold per limb*: a short contact is dropped if it overlaps a long contact of the same limb on another hold. *Still*: median limb speed over the contact at most `max_speed` (climber box heights per frame).

| Variant | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | hands F1 @>0 | false hand contacts | correct hand contacts | recall of contacts < 2 s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain rule (official) | 0.890 / 0.848 / **0.864** | 0.869 / 0.827 / **0.844** | 0.814 / 0.773 / **0.790** | 0.828 | 91 | 401 of 481 | 0.41 |
| + short contacts, one hold per limb | 0.870 / 0.898 / **0.882** | 0.836 / 0.863 / **0.847** | 0.776 / 0.800 / **0.785** | 0.849 | 103 | 427 of 481 | 0.72 |
| + short contacts, without one hold per limb | 0.837 / 0.910 / **0.868** | 0.807 / 0.877 / **0.836** | 0.751 / 0.816 / **0.779** | 0.833 | 140 | 437 of 481 | 0.74 |
| + short contacts, one hold per limb + still | 0.876 / 0.885 / **0.878** | 0.846 / 0.854 / **0.848** | 0.789 / 0.795 / **0.790** | 0.840 | 96 | 415 of 481 | 0.66 |

Values chosen per fold (10 folds):

- plain rule (official): `min_duration_s` 2.0 (10×)
- + short contacts, one hold per limb: `min_duration_s` 2.5; `short_contacts.min_duration_s` 1.0; `short_contacts.limbs` all (10×)
- + short contacts, without one hold per limb: `min_duration_s` 1.6; `short_contacts.min_duration_s` 1.0; `short_contacts.limbs` all (9×), `min_duration_s` 1.6; `short_contacts.min_duration_s` 1.0; `short_contacts.limbs` hands (1×)
- + short contacts, one hold per limb + still: `min_duration_s` 2.5; `short_contacts.min_duration_s` 1.0; `short_contacts.limbs` all (10×)

