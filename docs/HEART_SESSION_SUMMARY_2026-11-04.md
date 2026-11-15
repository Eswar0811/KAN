# Cardiac digital twin — session summary, 2026-11-04

This file records everything done in this session: the processes run, the outputs
produced, the results obtained, and where every file lives. All compute ran on
Kaggle (GPU T4×2); the scripts, configs and reports are in the local repo; the
output data, logs and figures live in the Kaggle notebook versions linked below.

Guide followed: `HEART_SIMULATION_IMPLEMENTATION_GUIDE.md` (Phase 9), then two
self-contained security follow-ups it lists as future work.

---

## 1. Where everything lives

| Thing | Location |
|---|---|
| Kaggle notebook (all compute) | https://www.kaggle.com/code/eswar08/notebooka138154bb5 |
| Notebook outputs (latest version) | https://www.kaggle.com/code/eswar08/notebooka138154bb5/output |
| EDGAR dataset (Charles_PSTOV-12-07-29) | https://www.kaggle.com/datasets/eswar08/charles-pstov-12-07-29 |
| GitHub source repo (original code) | https://github.com/Eswar0811/KAN |
| Local working copy (scripts, configs, docs) | `D:\CARDIAC DIGITAL TWIN\KAN` |

To open a specific version's data: on the notebook page use the version selector
(top of the **Output** tab), pick the version from the table below, then browse
its `results/` folder or download a log. The outputs were saved with
"Save output for this version" on each Quick Save.

### Notebook versions and what each holds

| Version | Contents | Key output files |
|---|---|---|
| #1 | Phases 4–8 results (first full pass) | results for volume, twins, forgery3d, probe_auroc, verification |
| #3 | Phase 1 → Phase 7 adaptive adversary | `results/adaptive_adversary/summary.json`, patient atria, EDGAR |
| #4 | **Phase 9**: 32 LaTeX macros + 8 figures | `results/tables/numbers3d.tex`, `results/figures/*.png` (+`.pdf`), 12 MB |
| #5 | **Hardened defence** (main + exploratory sweep) | `results/hardened_defence/summary.json`, `results/hardened_defence_explore/summary.json`, `ph.log`, `phx.log` |
| #6 | **Noise + model-mismatch robustness** | `results/noise_robustness/summary.json`, `pn.log` |
| #7 | **Conductivity-mismatch fix** | `results/mismatch_fix/summary.json`, `pm.log` |

The EDGAR dataset is mounted in the notebook at
`/kaggle/input/datasets/eswar08/charles-pstov-12-07-29/`.

---

## 2. Processes run today (in order)

### A. Phase 9 — numbers and figures
- Regenerated **every stage in one session** so all numbers come from one
  consistent set of runs: Phase 4 volume, Phase 5 twins (6000 and 20000 steps),
  Phase 6 FiberNet forgery (3 backbones × 8 seeds) and patient atria, Phase 7
  probe AUROC / EDGAR / adaptive adversary, Phase 8 verification.
- Ran `scripts/gen_numbers3d.py /kaggle/input/datasets/eswar08/charles-pstov-12-07-29`
  → **32 macros, 8 figures, nothing missing.**
- Fixed one plot (adaptive-adversary λ axis clipped) and regenerated.
- Saved as **Version #4** (outputs included).
- Report: `docs/HEART_PHASE9_FIGURES_REPORT.md`.

### B. Hardened defence vs the adaptive adversary
- New attacker that minimises the physics residual (autograd through the twin) as
  well as matching known-probe electrograms.
- New defence: claim-conditional calibrated null, two-sided z test at family-wise
  α = 0.05 (Bonferroni over 3 statistics), and **20 fresh audit probes** the
  attacker never trained on.
- Pre-registered gates `configs/phase7_hardened_gates.yaml` (revision 2; v1 was
  abandoned mid-run and the change is recorded in the file header).
- Ran `scripts/run_phase7_hardened.py` and an exploratory weak-residual sweep.
- Saved as **Version #5**.
- Report: `docs/HEART_PHASE7_HARDENED_DEFENCE_REPORT.md`.

### C. Noise and model-mismatch robustness
- Tested the hardened defence under electrogram measurement noise (σ 0.05–0.4) and
  under auditor/patient conductivity mismatch (healthy tissue m× nominal).
- Pre-registered gates `configs/phase7_noise_gates.yaml`.
- Ran `scripts/run_phase7_noise.py`.
- Saved as **Version #6**.
- Report: the "Robustness" section of `HEART_PHASE7_HARDENED_DEFENCE_REPORT.md`.

### D. Conductivity-mismatch fix
- Fixed the one hard failure found in C (20% conductivity error flagged every
  honest twin). Replaced the audit electrogram statistic with one invariant to
  a global amplitude shift (deviation from the probes' own median instead of
  from zero); a real scar's local amplitude drop still shows up, a uniform
  conductivity error cancels out.
- Pre-registered gates `configs/phase7_mismatch_fix_gates.yaml`.
- Ran `scripts/run_phase7_mismatch_fix.py`: PASS at 0%, 5%, 20% and a new 30%
  stress case — 0–1/10 false alarms, every attack still caught 3/3.
- Saved as **Version #7**.
- Report: the "Fix" section of `HEART_PHASE7_HARDENED_DEFENCE_REPORT.md`.
- One operational note: a click failure mid-upload briefly overwrote
  `aliev_panfilov_surface.py` on the Kaggle kernel. It was caught before the
  run started (the hash check failed, nothing launched); a clean re-upload
  restored it and the run proceeded normally. Verified afterward: all 6 key
  source files and every prior `results/` subfolder were byte-identical to
  before the incident.

---

## 3. Results obtained

### Phase 9 gates (all stages, one session)

| Stage | Gate |
|---|---|
| Phase 4 volume | PASS |
| Phase 5 twins, 20000 steps | PASS (MLP/ChebyKAN/B-spline rel 0.029 / 0.023 / 0.025) |
| Phase 5 twins, 6000 steps | MLP fails (0.059 > 0.05); KANs pass |
| Phase 6 FiberNet forgery | PASS (3 backbones × 8 seeds) |
| Phase 6 patient atria | FAIL 29/30 (ChebyKAN misses one atrium, ratio 1.000) |
| Phase 7 probe AUROC | partial: shape 0.00, amplitude 1.00 |
| Phase 7 EDGAR | median per-lead r 0.30; site id 0.18 (chance 0.045); body-surface blind to scar r 0.9989 |
| Phase 7 adaptive adversary | evades both monitors at λ 0.3–1 (the problem the follow-ups fix) |
| Phase 8 verification | PASS (skfem agrees to 1e-16; activation spread 0.36%) |

### Key Phase 9 macros (`results/tables/numbers3d.tex`)

`\heartGateFour` PASS · `\heartLvEpiPacedAngle` −39.7° ·
twins 6000 rel 0.0588 / 0.0395 / 0.0344 · twins 20000 rel 0.0294 / 0.0229 / 0.0249 ·
MLP forgery 0.240 / drop 1.528 / collapse 1.528 · `\heartGateSix` PASS ·
`\heartGateSixPatients` FAIL (29/30) · AUROC scar shape 0.00 / amplitude 1.00 ·
EDGAR median lead r 0.30 / site-id 0.18 / defence r 0.9989 ·
conv activation spread 0.0036 · skfem K diff 1.1e-16.

### Hardened defence — pre-registered gates **PASS**
All 9 pre-registered attack configurations caught 3/3; 1/10 honest leave-one-out
false alarm (limit ≤1). Exploratory sweep: 6 more configurations, all caught.

| λ_egm | λ_res | detected | still forged |
|---|---|---|---|
| 0 | 0 | 3/3 | 3/3 |
| 0.3 / 1 / 3 | 0 | 3/3 | 3/3 |
| 0.3 / 1 / 1 / 1 / 3 | 10 / 1 / 10 / 100 / 10 | 3/3 | 0/3 (forgery abandoned) |

### Noise and mismatch — pre-registered gates **PASS**
`noise_low` (σ 0.05, 0.1) and `mismatch_5pct` pass.

| σ | m | honest false alarms | attacks caught | result |
|---|---|---|---|---|
| 0.05 / 0.1 / 0.2 | 1.0 | 1/10 | 5/5 | pass (0.1 gated) |
| 0.4 | 1.0 | 1/10 | 4/5 (naive forgery escapes) | fail |
| 0.1 | 0.95 | 0/10 | 5/5 | pass (gated) |
| 0.1 | 0.8 | **10/10** | 5/5 | **fail → fixed, see §6** |

### Mismatch fix — pre-registered gate **PASS**
New scale-invariant audit statistic. Tested at σ = 0.1 (gated), m = 1.0 (control), 0.95, 0.8 (previously failing) and a new 0.7 (30% error) stress case.

| m (conductivity error) | honest false alarms | attacks caught | result |
|---|---|---|---|
| 1.0 (control) | 1/10 | 3/3 all attacks | pass |
| 0.95 (5% error) | 0/10 | 3/3 all attacks | pass |
| 0.8 (20% error — was 10/10 failing) | 0/10 | 3/3 all attacks | **pass** |
| 0.7 (30% error, new) | 0/10 | 3/3 all attacks | pass |

---

## 4. Figures produced (Phase 9)

All at 600 dpi PNG + PDF, in **Version #4** under `results/figures/`.

| File | Shows |
|---|---|
| `forgery3d_metrics.png` | forgery / drop / collapse ratios with 95% CI, per backbone |
| `residual_maps.png` | Route A residual: honest (bright scar ring) vs naive vs forged (erased) |
| `patient_direction.png` | per-atrium ratios, 10 atria × 3 backbones (the single miss in black) |
| `atria_gallery.png` | healthy activation, fibres, scar on the patient atria |
| `probe_auroc.png` | AUROC vs electrograms, shape/amplitude/rel_error scores |
| `adaptive_tradeoff.png` | residual leak and electrogram AUROC vs λ |
| `mesh_convergence.png` | activation time and blocked area vs mesh edge length |
| `edgar_torso.png` | EDGAR 120-lead torso: true scar vs forged healthy (difference < 0.1) |

To view: open the notebook, **Output** tab, Version #4, `results/figures/`.

---

## 5. Data / output index

| Path (in the notebook's `results/`) | Produced by | Version |
|---|---|---|
| `tables/numbers3d.tex` | `gen_numbers3d.py` | #4 |
| `figures/*.png`, `*.pdf` | `gen_numbers3d.py` | #4 |
| `forgery3d/summary.json` + `maps_*.npz` | `run_phase6_forgery3d.py` | #4 |
| `forgery3d_patients/summary.json` | `run_phase6_patient_atria.py` | #3/#4 |
| `probe_auroc/summary.json` | `run_phase7_probe_auroc.py` | #4 |
| `edgar3d/summary.json` | `run_phase7_edgar.py` | #3/#4 |
| `adaptive_adversary/summary.json` | `run_phase7_adaptive.py` | #3 |
| `verification/summary.json` | `run_phase8_verification.py` | #4 |
| `hardened_defence/summary.json` + `ph.log` | `run_phase7_hardened.py` | #5 |
| `hardened_defence_explore/summary.json` + `phx.log` | exploratory sweep | #5 |
| `noise_robustness/summary.json` + `pn.log` | `run_phase7_noise.py` | #6 |
| `mismatch_fix/summary.json` + `pm.log` | `run_phase7_mismatch_fix.py` | #7 |

Local companions (scripts, configs, reports, this summary) are under
`D:\CARDIAC DIGITAL TWIN\KAN\` in `scripts/`, `configs/`, `docs/`, and the
stage manifest `benchmark/manifest.yaml`.

---

## 6. Conductivity-mismatch fix (detail)

**Problem.** The hardened defence's audit statistic, `egm_amp_audit = mean|ln(ptp_twin/ptp_obs)|`,
compares each probe's predicted electrogram amplitude to the observed one under the
auditor's *nominal* conductivity. When the patient's healthy tissue conducts at a
different rate than nominal, every probe's log-ratio shifts by roughly the same
constant — the statistic cannot distinguish "globally off because conductivity
differs" from "a scar is really there." At 20% conductivity error this flagged
all 10 honest twins as forgeries.

**Fix.** A scale-invariant replacement:

```
egm_amp_pattern = mean_i |d_i - median_j(d_j)|,   d_i = ln(ptp_twin_i) - ln(ptp_obs_i)
```

A uniform conductivity error shifts every `d_i` by the same amount, which cancels
in the deviation from the probes' own median. A real scar's *local* amplitude
drop (only some probes affected) does not cancel, so detection is preserved.
`res_cal` and `res_q98` (the two residual-based statistics) are untouched; the
same claim-conditional null, two-sided z-test, and Bonferroni threshold apply.

**Result.** Pre-registered gate **PASS**, no failures, at 0%, 5%, 20% (the
previously-failing case) and a new 30% stress case — see the table in §3.
Honest false alarms went from 10/10 to 0/10 at 20% mismatch, and stayed 0/10
even at 30%. All three pre-registered attack types (naive, electrogram-only,
residual-aware) were still caught 3/3 at every mismatch level — the fix cost
nothing in detection power.

**Files:** script `scripts/run_phase7_mismatch_fix.py`; gates
`configs/phase7_mismatch_fix_gates.yaml`; output
`results/mismatch_fix/summary.json`; full write-up in the "Fix" section of
`docs/HEART_PHASE7_HARDENED_DEFENCE_REPORT.md`.

**Upload incident (caught, no data loss).** While uploading the fix code to the
Kaggle kernel, one click failed and the next typed block landed inside an
unrelated `%%writefile` cell instead of a fresh code cell, overwriting the live
copy of `src/solvers/aliev_panfilov_surface.py` on the kernel with that text.
This was caught before anything ran: a diagnostic cell showed the fix files had
not been written and the run had not launched. A clean re-upload restored
`aliev_panfilov_surface.py` to its exact original SHA-256
(`835883215021…`) and wrote the two fix files, each hash-checked before the run
started. After the run finished, all 6 key source files (including
`aliev_panfilov_surface.py` and the Phase 6/7 scripts) and every prior
`results/` subfolder (`adaptive_adversary`, `forgery3d`, `hardened_defence`,
`hardened_defence_explore`, `noise_robustness`, `edgar3d`, `twins3d`,
`verification`, …) were re-verified byte-identical to their state before the
incident. Nothing from Phases 4–9, the hardened defence, or the noise test was
lost or altered.

---

## 7. Open items / caveats

- Phase 6 patient-atria clause: FAIL 29/30 (one ChebyKAN atrium).
- Phase 7 shape score: AUROC 0, so that gate is only partial.
- MLP twin misses Gate 5 at 6000 steps (passes at 20000).
- openCARP cross-check: unavailable in the environment.
- Phase 2 PV/MV clipping: 12/27; Phase 3 CV band: 4/10.
- Defence margins come from nulls with training-seed variation only; the noise and
  mismatch tests in §3 probe beyond that. A joint noise-and-mismatch stress test
  (both varied together) has not been run.
- At σ = 0.4 electrogram noise a naive forgery is no longer detected — the
  electrogram channel genuinely carries no signal at that SNR; this is not yet
  addressed (unlike the conductivity-mismatch case, which is fixed).
- The narrow λ_res range between 0 and 0.01 (exploratory sweep) is untested.
- Figures and output data are on Kaggle (Versions #4–#7); they have not been
  copied into the local `results/` folder.
