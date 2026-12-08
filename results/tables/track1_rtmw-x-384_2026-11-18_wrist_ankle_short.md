# Track 1 — rtmw-x-384_2026-11-18, wrist_ankle + short-contact rule (one hold per limb)

Macro average over 22 videos, LOPO (10 folds), objective mean_f1.

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| LOPO-tuned, all | 0.745 / 0.780 / **0.757** | 0.719 / 0.752 / **0.731** | 0.646 / 0.673 / **0.655** | 0.830 |
| LOPO-tuned, hands | 0.834 / 0.924 / **0.872** | 0.802 / 0.885 / **0.837** | 0.742 / 0.814 / **0.772** | 0.834 |
| LOPO-tuned, feet | 0.643 / 0.636 / **0.630** | 0.625 / 0.621 / **0.614** | 0.542 / 0.535 / **0.531** | 0.825 |
| default config, all | 0.582 / 0.407 / **0.475** | 0.352 / 0.249 / **0.289** | 0.192 / 0.135 / **0.157** | 0.699 |
