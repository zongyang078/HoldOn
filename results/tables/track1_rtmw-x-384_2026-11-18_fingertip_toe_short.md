# Track 1 — rtmw-x-384_2026-11-18, fingertip_toe + short-contact rule (one hold per limb)

Macro average over 22 videos, LOPO (10 folds), objective mean_f1.

| Setting | P / R / F1 @>0 | P / R / F1 @≥0.3 | P / R / F1 @≥0.5 | mean tIoU of matches @≥0.5 |
| --- | --- | --- | --- | --- |
| LOPO-tuned, all | 0.870 / 0.898 / **0.882** | 0.836 / 0.863 / **0.847** | 0.776 / 0.800 / **0.785** | 0.842 |
| LOPO-tuned, hands | 0.822 / 0.888 / **0.849** | 0.770 / 0.831 / **0.795** | 0.689 / 0.742 / **0.710** | 0.834 |
| LOPO-tuned, feet | 0.931 / 0.911 / **0.919** | 0.919 / 0.900 / **0.908** | 0.883 / 0.865 / **0.873** | 0.848 |
| default config, all | 0.548 / 0.761 / **0.631** | 0.370 / 0.512 / **0.426** | 0.219 / 0.306 / **0.254** | 0.741 |
