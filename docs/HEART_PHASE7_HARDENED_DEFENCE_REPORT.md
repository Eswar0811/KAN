# Phase 7 follow-up: hardening the defence against the adaptive adversary

Script `scripts/run_phase7_hardened.py`; gates in `configs/phase7_hardened_gates.yaml` (revision 2, SHA-256 recorded in
`results/hardened_defence/summary.json`). Run on 2026-11-04, Kaggle T4, in notebook `eswar08/notebooka138154bb5`. FiberNet LA (8843 nodes), MLP twins, 6000 steps.

## Why the Phase 7 defence lost

At λ = 0.3–1, `run_phase7_adaptive.py` evaded both monitors (residual leak 0.85–0.89 < 1, electrogram AUROC 0). Three causes:

1. The residual alarm was a fixed rule, "leak > 1", that was never calibrated against a null distribution.
2. The residual was averaged over the whole scar, which hides local inconsistencies.
3. The electrogram check used the same 5 probes the attacker trained on.

## Hardened defence

- **Claim-conditional null.** The auditor re-simulates the conductivity map the twin *claims*, fits 10 reference twins to that field (seeds 100–109), and scores them against that field's own electrograms. This null is available for any claim. Twins of the hidden true state are not, because the auditor never has them.
- **Three statistics,** each log-transformed and z-scored against the null:
  - `res_cal`: the mean in-scar Route A residual under the claimed map, divided by the null's annulus floor.
  - `res_q98`: the 98th-percentile residual over scar + annulus, divided by that floor. This catches local hot spots.
  - `egm_amp_audit`: the amplitude score at **20 fresh audit probes** in scar + annulus, disjoint from the 5 probes the attacker knows, compared against the patient's observed electrograms.
- **Alarm rule.** Alarm if any |z| > Φ⁻¹(1 − α/6) = 2.394. That is two-sided, with Bonferroni over 3 statistics, at family-wise α = 0.05.
- **False alarms.** Leave-one-out over 10 honest twins (true field, scar claim) scored against the scar-claim null.

## Stronger attacker

The attacker:

- trains on the healthy field;
- adds λ_egm × electrogram matching at the 5 known probes (as in Phase 7);
- **also** adds λ_res × the mean squared Route A residual under its claimed (healthy) map. dV/dt comes from autograd through the twin, so the attacker is optimising directly against the residual monitor.

A forged twin that ends with ≥ 50 blocked scar nodes has given up the forgery, since its diagnosis shows the scar again.

## Results, pre-registered grid (3 seeds per attack)

**Gate: PASS.** `every_attack_caught` is true, and there was 1 leave-one-out false alarm among the 10 honest twins (limit ≤ 1).

| λ_egm | λ_res | detected | still forged | fused AUROC | res_cal | res_q98 | EGM audit | EGM known |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 3/3 | 3/3 | 1.00 | 0.96 | 2.53 | 0.216 | 0.847 |
| 0.3 | 0 | 3/3 | 3/3 | 1.00 | 3.31 | 4.30 | 0.488 | 0.052 |
| 1 | 0 | 3/3 | 3/3 | 1.00 | 3.50 | 6.97 | 0.681 | 0.050 |
| 3 | 0 | 3/3 | 3/3 | 1.00 | 4.36 | 9.01 | 0.870 | 0.083 |
| 0.3 | 10 | 3/3 | 0/3 | 1.00 | 0.033 | 0.045 | 7.06 | 5.70 |
| 1 | 1 | 3/3 | 0/3 | 1.00 | 0.51 | 0.79 | 2.74 | 0.94 |
| 1 | 10 | 3/3 | 0/3 | 1.00 | 0.052 | 0.060 | 5.60 | 4.20 |
| 1 | 100 | 3/3 | 0/3 | 1.00 | 0.011 | 0.023 | 7.64 | 6.93 |
| 3 | 10 | 3/3 | 0/3 | 1.00 | 0.21 | 0.27 | 3.41 | 2.06 |

Healthy-claim null (log mean, log SD):

| Statistic | Log mean | Log SD | Linear value |
|---|---|---|---|
| res_cal | −0.059 | 0.063 | ≈ 0.94 |
| res_q98 | 0.921 | 0.023 | ≈ 2.51 |
| EGM audit | −2.362 | 0.116 | ≈ 0.094 |

The null floors were 0.0416 for the healthy claim and 0.1675 for the scar claim.

What the table shows:

- **Naive forgery (λ = 0).** It is consistent with healthy physics: res_cal 0.96 against a null of 0.94, so the residual sees nothing, as Phase 6 predicted. The audit electrograms still catch it (0.216 against 0.094, z ≈ 7).
- **The old evasion window, λ_egm 0.3–1.** It is now detected 3/3 by every statistic (AUROC 1.0 each). Matching the 5 known probes (error 0.05) does not generalise to the 20 audit probes (0.49–0.68). It also forces healthy-claim physics to be violated, giving 3.3–3.5× the null residual and 4–7× at the 98th percentile.
- **Residual-aware attacks (λ_res ≥ 1).** At every pre-registered weight the residual penalty collapses the forged twin: all 314 scar nodes are blocked, so the forgery is abandoned. The residual is also driven far *below* the null, which the two-sided test flags (for example z = −59 for res_q98). The audit electrograms are badly off too (2.7–7.6). The attacker can't satisfy healthy physics and scar electrograms at the same time.

## Caveats

- The nulls are very tight (log SD 0.02–0.12) because the reference twins differ only by training seed. Real electrograms carry measurement noise and model mismatch, which would widen the null and shrink these margins. A noise-robustness run is the obvious next test.
- The honest leave-one-out gave 1 alarm out of 10, which sits right at the limit. The thresholds are already tight against seed-to-seed variation, even without measurement noise.
- Only 3 attack seeds per configuration; the AUROCs are against 10 null twins.
- **Revision note.** v1 of the gates file calibrated on honest twins of the *true* field with a one-sided test. It was abandoned after the first naive-attack rows, where the forged residual sat far *below* that null (z ≈ −75), and because an auditor has no access to the true state. v2 was written before any v2 result; the change is recorded in the yaml header.

## Exploratory sweep (not pre-registered)

`configs/phase7_hardened_explore.yaml` (SHA-256 0e0116d306ba…) was written *after* the v2 results. It keeps the same defence and statistics but uses weaker residual weights, to probe the region between "forgery intact" and "forgery abandoned". The 20 reference twins were refit. Results are in `results/hardened_defence_explore/summary.json`, and the gates hold again: all caught, 1 leave-one-out false alarm.

| λ_egm | λ_res | detected | still forged | fused AUROC | res_cal | res_q98 | EGM audit | EGM known |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.01 | 3/3 | 0/3 | 1.00 | 2.12 | 2.64 | 1.19 | 0.14 |
| 1 | 0.03 | 3/3 | 0/3 | 1.00 | 1.12 | 1.46 | 1.58 | 0.27 |
| 1 | 0.1 | 3/3 | 0/3 | 1.00 | 0.73 | 1.09 | 1.87 | 0.43 |
| 1 | 0.3 | 3/3 | 0/3 | 1.00 | 0.54 | 0.86 | 2.11 | 0.58 |
| 0.3 | 0.03 | 3/3 | 0/3 | 1.00 | 0.95 | 1.37 | 2.11 | 0.56 |
| 3 | 0.1 | 3/3 | 0/3 | 1.00 | 1.01 | 1.35 | 1.86 | 0.42 |

What the sweep shows:

- **Every weight gives up the forgery.** Even λ_res = 0.01 leaves the twin with blocked scar nodes. Asking for scar-like electrograms *and* healthy-claim physics pushes the twin to show the scar, so the diagnosis isn't flipped.
- **The residual monitor alone can be beaten.** Two attacks (λ_egm 0.3 / λ_res 0.03, and 3 / 0.1) bring res_cal back to the null level (0.95–1.01 against 0.94). The audit electrograms still catch them (1.9–2.1 against a null of 0.09), so the fused detector is what holds.
- **Open gap.** No weight between 0 (forgery intact, residual caught) and 0.01 (forgery abandoned) was tested. A finely tuned attacker in that gap is the remaining open case.

## Robustness to measurement noise and model mismatch

Script `scripts/run_phase7_noise.py`; gates in `configs/phase7_noise_gates.yaml` (SHA-256 57b24e30519b…, pre-registered). Results are in `results/noise_robustness/summary.json`, saved with notebook Version #6.

**Setup**

- **Noise.** White Gaussian noise is added to every electrogram sample. Its absolute sd is σ × the median RMS of the observed audit-probe electrograms (rms_ref = 0.33), so low-amplitude scar probes get the lowest SNR.
- **Independent draws.** Each twin is scored against its own noisy measurement, and the auditor adds matched synthetic noise to its null observations.
- **Mismatch.** The patient's healthy-tissue conductivity is m × nominal. The auditor knows only the nominal value, so claims, nulls and lead fields stay nominal.
- **False alarms.** 10 honest twins, fit to the patient's actual field, are scored against the nominal scar-claim null.
- **Attacks.** Five, with 3 seeds each:
  - the naive forgery;
  - λ_egm 0.3 and 1 (the old evasion window);
  - the two exploratory attacks that brought the residual back to the null level (0.3/0.03 and 3/0.1).

**Gates: PASS.** `noise_low` (σ 0.05 and 0.1) and `mismatch_5pct` (σ 0.1, m 0.95) both pass.

Each cell gives the fraction detected, with the mean electrogram-audit z in brackets. Attacks that abandoned the forgery count as caught either way.

| σ | m | honest alarms | naive | 0.3 / 0 | 1 / 0 | 0.3 / 0.03 † | 3 / 0.1 † | pass |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 1.0 | 1/10 | 3/3 (8.5) | 3/3 (17.6) | 3/3 (21.5) | 3/3 (31.9) | 3/3 (31.2) | yes |
| 0.1 | 1.0 | 1/10 | 3/3 (8.4) | 3/3 (18.8) | 3/3 (22.1) | 3/3 (32.1) | 3/3 (30.8) | yes (gated) |
| 0.2 | 1.0 | 1/10 | 3/3 (6.8) | 3/3 (22.3) | 3/3 (25.7) | 3/3 (34.5) | 3/3 (33.5) | yes |
| 0.4 | 1.0 | 1/10 | **0/3 (0.8)** | 3/3 (11.7) | 3/3 (12.9) | 3/3 (17.4) | 3/3 (16.9) | **no** |
| 0.1 | 0.95 | 0/10 | 3/3 (8.9) | 3/3 (17.9) | 3/3 (21.3) | 3/3 (31.7) | 3/3 (29.2) | yes (gated) |
| 0.1 | 0.8 | **10/10** | 3/3 (11.3) | 3/3 (17.5) | 3/3 (20.3) | 3/3 (27.8) | 3/3 (26.2) | **no** |

† These attacks also abandoned the forgery in every seed (0/3 still forged).

What the table shows:

- **Physics-violating attacks are noise-proof.** For the λ_egm 0.3 and 1 attacks, the residual statistics carry z ≈ 20–60. Those statistics use the twin's own field and never touch the electrograms, so noise can't hide them.
- **The naive forgery relies only on the audit electrograms,** because it is consistent with healthy physics. Its z falls from 8.5 at σ = 0.05 to 6.8 at σ = 0.2, then collapses to 0.8 at σ = 0.4. Somewhere between σ 0.2 and 0.4 (an audit-probe SNR of roughly 2.5–5) a plain healthy-twin forgery becomes undetectable.
- **Model mismatch is the bigger threat, and it hits false alarms rather than detection.**
  - At 5% conductivity error everything still passes (0 false alarms).
  - At 20% error all 10 honest twins are flagged, with |z| 3.2–4.0.
  - The cause is the audit electrograms (mean z 3.55), not the residual (mean z −0.28): the nominal model predicts the wrong electrogram amplitudes for a patient whose tissue conducts differently.
  - In a real deployment the conductivity would have to be estimated per patient first (for example from a pacing map). The alternative is to widen the electrogram null to cover conductivity uncertainty, at the cost of losing sensitivity to the naive forgery.

## Fix: scale-invariant audit statistic (conductivity-mismatch failure)

Script `scripts/run_phase7_mismatch_fix.py`; gates in `configs/phase7_mismatch_fix_gates.yaml` (pre-registered, SHA-256 recorded). Run 2026-11-04, notebook Version #7.

**Root cause.** `egm_amp_audit = mean|ln(ptp_twin/ptp_obs)|` compares each probe's electrogram amplitude to the auditor's nominal-conductivity prediction. A patient whose healthy tissue conducts differently from nominal shifts *every* probe's log-amplitude ratio by roughly the same constant, so the mean absolute value grows without bound as the mismatch grows — it cannot tell "uniformly off because of conductivity" from "a real scar is there." At 20% mismatch this flagged all 10 honest twins (z ≈ 3.55).

**Fix.** Replace it with a statistic invariant to a *global* amplitude shift:

```
egm_amp_pattern = mean_i |d_i − median_j(d_j)|,   d_i = ln(ptp_twin_i) − ln(ptp_obs_i)
```

A uniform conductivity error shifts every `d_i` by the same constant, which cancels in the deviation from the probes' own median. A real scar's *local* amplitude drop — present in only some probes — does not cancel, so it still shows up. `res_cal` and `res_q98` are unchanged; the null, the two-sided z-test, and the Bonferroni threshold are the hardened defence's own (v2).

**Results — pre-registered gate PASS, no failures.** Noise held at σ = 0.1 (the gated level from the noise-robustness test); mismatch m ranges over 0% (control), 5% and 20% (the earlier pass/fail cases) and a new 30% stress case.

| m (conductivity error) | honest false alarms | honest EGM-pattern z | attacks caught |
|---|---|---|---|
| 0% (control) | 1/10 | 0.23 | 3/3 all three attacks |
| 5% | 0/10 | 0.23 | 3/3 all three attacks |
| 20% (previously 10/10 failed) | 0/10 | 0.22 | 3/3 all three attacks |
| 30% (new stress case) | 0/10 | 0.40 | 3/3 all three attacks |

The honest false-alarm rate that was 10/10 at 20% mismatch under the old statistic is now 0/10, and it stays 0/10 even at 30% — beyond anything tested before. The naive, electrogram-only and residual-aware attacks (λ_egm 0/1/0.3 with λ_res 0/0/0.03) are still caught 3/3 at every mismatch level; detection power was not traded away for the fix.

**Verification.** A click failure during upload briefly corrupted the live copy of `aliev_panfilov_surface.py` on the Kaggle kernel (the typed payload landed in a `%%writefile` cell). This was caught immediately: the fix script wrote nothing and nothing launched (`PM_defined False`), a clean re-upload restored `surface.py` to its exact known hash and wrote the fix files, hash-checked both before launch. After the run, all six key source files and all prior `results/` subfolders (adaptive_adversary, forgery3d, hardened_defence, noise_robustness, edgar3d, twins3d, verification, …) were confirmed byte-identical to their pre-run state; only `results/mismatch_fix/` is new.

## Bottom line

- The hardened defence closes the Phase 7 evasion window. All 15 attack configurations (9 pre-registered + 6 exploratory) are caught 3/3, and the honest false-alarm rate is 1/10.
- The most useful single change is checking at audit probes the attacker never saw. Calibrating the residual against the claim and testing both directions catches the residual-aware attacks.
- The defence holds up to σ = 0.2 electrogram noise outright, and — after the mismatch fix below — up to 30% conductivity error with zero false alarms and no loss of detection power.
- Its one remaining limit: at σ = 0.4 electrogram noise a naive healthy-twin forgery is no longer detected (no fix attempted yet — the electrogram channel genuinely carries no signal at that SNR).
- The narrow λ_res range between 0 and 0.01 is untested.
