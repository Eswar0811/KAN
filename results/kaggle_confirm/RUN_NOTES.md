# Confirmation run: notes

Source: Kaggle run 389101482 (notebook `kaggle_confirm_block_1.ipynb`, GPU T4 x2, QUICK = False, 8,149 s). A second, identical run without Phase 6 (389097157, 7,781 s) was started earlier and was not downloaded; the plan and seeds are the same.

Change made to the notebook before the full run: in `confirm/argo.py` a channel whose name contains a hyphen counts as the bipolar channel. Quick test (run 389013661) had picked `20A_10`; the full run reads `20A_9-10` as bipolar and `20A_9`, `20A_10` as the unipolar pair. The locked plan (`plan.py`) was not changed. The quick-test verdict was ignored, as the guide says.

Not included, because their terms restrict sharing or they are large: `argo_noise.npz`, the challenge images, and `confirm_out/banks/` (the simulation files).

## Verdicts (from `confirm_out/summary.json` and `confirmability.json`)

- Ten-probe shape rule: NOT PASSED. Median correct 1.00, worst wrong 0.67 (pt_4498CA6D image scar, human cell, block missed). 8 of 8 compact patient lesions testable.
- Confirmability map: PASSED. Median rank correlation 0.91; better than scar depth and low voltage in 44 of 49 test conditions.

By test set (shape, 10 probes, 10% white noise): testA, testB and testC had no wrong answer above 0%; testD (image-based scars) had a worst block-missed share of 0.67 and 11 of 181 conditions above 10% wrong, mostly human-cell runs on 4498CA6D, 3DA0T2V6 and 23X6SY44.

The map fails in the same place as the rule: on pt_4498CA6D_image the twin calls 117 of 120 sites decisive (median C 0.79) but rank correlation is about 0, so the twin's own prediction is wrong there.

Per the guide: the rule was not tuned and not rerun after seeing this result. Do not change the rule and rerun on the same test conditions.
