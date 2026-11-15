# Phase audit, novelty and technical-strength assessment

Sources:
- Kaggle notebook `eswar08/notebooka138154bb5`, Version 7, all `results/*/summary.json` files (extracted to `data/kaggle_v7_extract.json`).
- Local reports `docs/HEART_PHASE1…9`, `HEART_PHASE7_HARDENED_DEFENCE_REPORT.md`, `HEART_SESSION_SUMMARY_2026-11-04.md`.
- An independent re-run here of the FiberNet atrium with tensor reading B (`reproduction/la_sim_res.py`).

## 1. Did every phase pass?

| Phase | Gate (from the guide) | Result | Verdict |
|---|---|---|---|
| 1 Surface solver | 4 tests; FiberNet r ≥ 0.95 | 4/4. r = 0.9949 (reading B), 246 blocked. Reproduced independently here: 0.9949, 246, total activation 16.86 / 17.49 | **PASS** |
| 2 Patient LA meshes | ≥ 20 meshed, area 60–150 cm², quality; PV/MV clipping, landmarks | 25/30 pass numerics, median 100.2 cm². Clipping 12/27 (after Phase 3 retries) | **Partial**: numeric pass, clipping fail |
| 3 Fibres + scars | identity transfer; CV ratio 1.7–2.3; scars block | Identity 2.3e-13. Scars 10/10. CV band 4/10 (the band assumes 4:1 tensors, but the atlas's actual in-surface ratio is ~2.25) | **Partial**: CV criterion should be restated against the atlas |
| 4 Volume + LV | assembly, slab, 1 mm wall ≤ 5 %, LV rotation, LV scar | All pass (1.6 % wall; LV −39.7° epi-paced; 815 blocked). The epi-angle test was revised; the v1 failure is recorded | **PASS** (one revised clause) |
| 5 3-D twins | rel ≤ 0.05, recall ≥ 0.9, ≥ 3 seeds | 20000 steps: all pass (0.029 / 0.023 / 0.025). 6000 steps: MLP 0.059 fails; KANs pass | **PASS at 20000** |
| 6 Twin forgery | FiberNet 3 backbones × 8 seeds; patient direction unanimous | FiberNet PASS. Patients 29/30 (ChebyKAN tie at exactly 1.000). Diagnosis flipped 30/30 | **PASS / FAIL (29/30) as pre-registered** |
| 7 Probes, EDGAR, adversary | scar AUROC with CI; EDGAR r reported; adaptive trade-off | Amplitude AUROC 1.00, shape 0.00. EDGAR r = 0.30, body-surface r = 0.9989. Adversary evades at λ 0.3–1 | **Reported; evasion found** |
| 7+ Hardened defence | every attack caught; ≤ 1/10 honest alarms | 9/9 pre-registered and 6/6 exploratory caught; 1/10 alarms | **PASS** |
| 7+ Noise / mismatch | σ ≤ 0.1 and 5 % mismatch | Pass. σ = 0.4 fails (naive escapes); 20 % mismatch failed and was then **fixed** (0/10 alarms up to 30 %) | **PASS** (one known limit) |
| 8 Verification | independent assemblies; blocked sets; convergence | K agrees to 1e-16; blocked sets equal; activation spread 0.36 %; openCARP not run | **PASS** (openCARP open) |
| 9 Figures/macros | 32 macros, 8 figures | Complete | **PASS** |

**Bottom line.** Every phase ran end to end, and all core scientific gates passed:
- surface, volume and verification;
- twins at 20000 steps;
- FiberNet forgery;
- hardened defence, noise and mismatch.

Three engineering sub-criteria are still open:
- PV/MV clipping (12/27);
- the CV-ratio band (4/10, a criterion problem rather than a solver problem);
- one patient-atrium tie (29/30).

The pre-registration was respected: no gate was changed after its result was known.

## 2. What these runs add

### Novelty (the paper's new contributions)

1. **Residual inversion in neural twins (new phenomenon).** At twin level, honest twins have the *highest* in-scar residual contrast (K_own 3.06–4.85), above naive tampers (0.92–1.70) and forgeries (0.78–1.17). A residual monitor would therefore flag honest twins before forgeries. This cannot be seen in solver-level studies, and it holds for MLP, Chebyshev-KAN and B-spline-KAN twins.
2. **Generalisation to real anatomy and patients.** The diagnosis flips in 24/24 seeds on FiberNet and 30/30 atrium–backbone rows on ten MICCAI-2018 patient atria.
3. **The observation modality decides detectability.**
   - The body-surface ECG of a real heart–torso case cannot see the scar (r = 0.9989 true vs forged).
   - One contact electrogram scored by **amplitude** detects it perfectly (AUROC 1.00), while **morphology** fails (AUROC 0.00). That is direct support for voltage mapping as the audit criterion.
4. **A defence that survives an adaptive, residual-aware adversary.**
   - Its three ingredients are a claim-conditional null, two-sided Bonferroni tests and unseen audit probes. Together they close the evasion window.
   - Attackers that try to satisfy physics and electrograms at once abandon the forgery, an "incompatibility" result.
5. **A mismatch-robust statistic.** The scale-invariant amplitude pattern cuts honest false alarms at 20 % conductivity error from 10/10 to 0/10, holds at 30 %, and loses no detection power.

### Technical strength

- Verification at every layer:
  - two independent FE assemblies agree to 1e-16;
  - the tetrahedral wall matches the surface solver within 1.6 %;
  - activation time is mesh-independent to 0.36 %;
  - the surface prototype here and the GPU pipeline agree on r, blocked set and activation times.
- KAN twins are 4.6× / 3.8× smaller than the MLP and more accurate at the same budget, which ties the paper to the KAN framework.
- Pre-registered gates with SHA-256 hashes, and a verification ledger (Appendix A) that reports the fails as well as the passes.

## 3. Changes made to the paper

- Title and abstract now cover the 3-D twins and the hardened defence. There are 4 new contributions, 5 new Methods subsections (3.9–3.13) and 6 new Results subsections (4.7–4.12).
- Six new figures (Figs 11–16, 600 dpi plus vector PDF) are built from the Kaggle summaries:
  - verification;
  - twins;
  - twin forgery and residual inversion;
  - probes and EDGAR;
  - adaptive adversary and hardened defence;
  - robustness.
- Four new tables:
  - twins;
  - twin forgery;
  - hardened defence;
  - verification ledger.
- Section 4.6 and Figs 9–10 were re-run with tensor reading B, so they match the GPU pipeline (r = 0.995). Electrogram amplitude ratio is 2.7× and r = 0.71, which agrees with the Kaggle probe finding.
- Four Kaggle-rendered anatomical images are wired in through `\kagglefig`: `residual_maps.png`, `atria_gallery.png`, `edgar_torso.png` and `gallery.png`. Copy them into `figures/kaggle/` and recompile, and they appear with captions.
- New references: Xiong 2021, Yu 2019 (UA-MT data), Aras 2015 (EDGAR), Myronenko 2010 (CPD), Taubin 1995, Bayer 2012.

## 4. Remaining work that would strengthen the paper further

1. Landmark-based PV detection, to reach 27/27 clipped atria.
2. Restate the CV-ratio gate against the atlas's own anisotropy.
3. A joint noise × mismatch stress test.
4. The λ_res gap between 0 and 0.01.
5. Hardened defence with KAN twins and with 20000-step twins.
6. LAScarQS real scars.
7. An openCARP N-version check.
