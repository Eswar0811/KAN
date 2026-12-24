# What was fixed, how it was before, and what the fixes did for the research

Project: residual blind-spot study for cardiac digital twins (repository `Eswar0811/KAN`, branch `corrections`).
Written 24 December 2026 from the three guides (`Fixation guide cardiac twin manuscript.md`, `Cardiac_twin_implementation_guide.md`,
`Misalignment_fixes.md`), the saved result files and the git history (54 commits).

"Before" means the paper and repository as they stood when the Fixation guide was written (15 December 2026), using the values the paper
printed then. "After" means the repository now: every number is in `results/paper_numbers.json` with a status and a source file, and
`manuscript/main.tex` is built from it. Where a rating of validity or value is given it is my judgement from the evidence named next to it,
not a measured score.

---

## 1. Summary

**Verdict.** The main finding survived every correction: a physics-residual check rates an adjusted alternative twin as consistent while it
reports conduction through a true block. What changed is how much of it can be defended. Two code errors that altered printed numbers were
removed, one claim that contradicted the repository's own results was replaced, the numbers now trace to files, and the paper now asks a
sharper question (which measurements confirm a block, and how many) instead of only reporting the residual result.

| | Before | After |
| --- | --- | --- |
| Code errors that changed printed numbers | 2 (planar equation; atrium tensor) | 0 known; both corrected and reran |
| Claims that contradicted the repository | 1 ("a remote probe does not separate the twins") | Replaced by the measured picture (section 5) |
| Source of each printed number | Hand copied; several from logs | One file, `paper_numbers.json`; 31 sections, each with a status and an existing source file, checked by `scripts/check_paper_numbers.py` |
| Neural twins for the slow-conduction family | None (solver only) | 96 twins (3 networks x 8 seeds x 4 fields); the diagnosis flipped in all 72 slow or healthy fits (9 cells x 8 seeds) |
| Probe budget | One estimate on known twins | Held-out test: more than 300 activation-time probes at 1% timing error (design fixed before the run) |
| Baselines | None | Conductivity sweep, seed ensemble, ensemble Kalman, channel scar, ten patient atria |
| Robustness checks | None | Seven (Fixes 1, 4, 5, 5b, 6, 7a, 9 of the GPU revision), run twice where cheap and reproduced exactly |
| Manuscript | Old numbers, old terms, 4,854-cell block | Rebuilt from the numbers file; no old value or old term found by the search script |

**What the corrections did not do.** The manuscript is not compiled (no LaTeX here), several statements need the authors (10 `\AUTHOR` flags),
the earlier journal submissions are unsettled, and Fixes 2, 7b and 8 of the GPU-revision plan have no scripts. See section 9.

---

## 2. The two code errors (Fixation guide, Errors A and B)

### Error A: the planar solver used a different equation from the paper

| | Before | After |
| --- | --- | --- |
| Equation in the solver | D . laplacian(V) | div(D grad V), as in Eq. (1) and in the residual |
| Where it differed | At the patch edge, where D changes | Same operator everywhere (solver, dataset script, geometry sweep, inverse loss, Section 3.5 sweep, Fenton-Karma) |
| Test | None | `tests/test_conservative_diffusion.py`, second-order accuracy with varying D |

**How it helped.** Proposition 1 says the exact state has zero residual. With two equations that was false at the patch edge, and a reviewer
who opened the code would have found it. Now the proposition and the code agree.

**Effect on the numbers (planar, 8 seeds):**

| Quantity | Printed before | Now |
| --- | --- | --- |
| K_own, reference twin | 2.23 [1.80, 2.67] | 2.51 [2.06, 2.97] |
| K_own, fixed-conductivity twin | 21.47 [19.68, 23.25] | 21.49 [19.67, 23.30] |
| K_own, adjusted twin | 1.77 [1.64, 1.90] | 1.77 [1.65, 1.90] |
| K_cal, fixed-conductivity twin | 2.62 [2.11, 3.13] | 3.31 [2.63, 4.00] |
| MAE of V, reference twin | 0.0102 | 0.0121 |
| Presented field shows no block (adjusted) | 8 of 8 | 8 of 8 |

**Validity: high.** The corrected values match the guide's independent refit to the last digit (e.g. K_own 21.49 [19.67, 23.30] against [19.68, 23.29]),
and the conclusion (adjusted twin below the reference twin, fixed twin stands out) is unchanged.

### Error B: the atrium figures mixed two fibre tensors

| | Before (reading A) | After (reading B) |
| --- | --- | --- |
| Match to the dataset's activation map (Pearson r) | 0.958 | 0.995 |
| Total activation, scar / healthy | 28.1 / 27.8 | 17.5 / 16.9 |
| K_own, reference / fixed / adjusted | 1.54 / 130 / 0.64 | 4.63 / 717 / 1.28 |
| Scar electrogram correlation (the old headline) | 0.26 | 0.71 |
| Scar electrogram amplitude ratio | 7.5 | 2.7 |
| Inactive scar nodes, true / alternative | 246 / 0 | 246 / 0 |

**How it helped.** Every atrium figure now uses one tensor, the one that fits the dataset best and the one the neural-twin, probe and noise runs
already used. The paper's Methods and its numbers now describe the same thing.

**Effect on the claims.** The finding that matters (246 inactive nodes for the truth, none for the alternative) did not move. The abstract's electrogram
claim did: a correlation of 0.26 became 0.71, so the two waveforms look alike and differ mainly in amplitude. The paper now leads with amplitude.
**Validity: high** (three readings reran, 246 nodes in each).

---

## 3. The seven fixes of the Fixation guide

| # | Problem before | Change | After | Effect on the research |
| --- | --- | --- | --- | --- |
| 1 | The planar run stopped at T = 15, before activation ended. 1,408 of the 4,854 "blocked" cells lay outside the patch and all activate by T = 20 | Run to T = 60 to define the block; twins and residual window stay on the first 15 units | 2,008 inactive cells (39% of the patch), unchanged to T = 150; grid check at T = 30: 41, 38 and 36% | The block is real but smaller than printed. The fold values 2844, 1879, 541 and "126 times" were deleted. Now: 95% of the block remains up to D = 3.8e-4, every cell activates from 5.6e-3; Section 3.5 is 421-fold (was 402) |
| 2 | The planar result could not be reproduced from the paper (stimulus not stated) | Stimulus amplitude, duration, strip width and activation threshold written into Methods | The guide's own check reproduced the old 4,854 count with these settings and the old equation | Reproducibility; reviewers can rerun it |
| 3 | K_cal flagged nothing: its intervals for the reference and fixed twins overlap (2.51 [2.06, 2.97] against 3.31 [2.63, 4.00]) | K_own is the detector; K_cal moved to the supplement as a residual level | Stated in the Methods | Removed a metric that looked like a detector and was not |
| 4 | K_own needs the patch position, which a real monitor would not know | Added a scan over discs on the residual map | Scan score: reference 5.15 [4.46, 5.85], fixed 64.65 (lowest seed 36.1), adjusted 2.20 [2.03, 2.37] | The conclusion holds without knowing where the patch is |
| 5 | "Electroanatomical maps" read as if real | Wording changed to "simulated"; data and ethics wording for the patient-derived atria flagged | Statements drafted; the licence and ethics lines still need the authors | Honest description of the data |
| 6 | "Synthetic twin" (everything is synthetic), "structural blind spot" (Keinan 2026 uses it for a different mechanism) | "Alternative twin", "adjusted alternative twin", "conductivity blind spot" | `scripts/check_old_values.py` finds 0 old terms in the manuscript | Clearer and not confusable with a published term |
| 7 | Title promised only the residual result | Title now asks which measurements confirm a block | The title and structure match the experiments done | The paper argues one question end to end |

**Validity.** Fixes 1 to 4 are high: each is a rerun with a numeric check and the old value is reproducible. Fixes 5 to 7 are editorial and
verified by search. Keinan 2026 was read only as an abstract; the paper's comparison with it stays flagged for the authors.

---

## 4. The new experiments (research gaps 1 to 4)

| Gap | Before | After | Evidence |
| --- | --- | --- | --- |
| 1. State and conductivity change together and the diagnosis flips (plane) | Corrected equation not yet run | Eight seeds; adjusted twin flagged as consistent in 8 of 8 | `results/kaggle_rerun/planar_table1/` |
| 2. Fibre-resolved atrium | Mixed tensors | One tensor; 3 networks x 8 seeds | Diagnosis flipped in every neural fit of the slow family |
| 3. "A remote probe does not separate the twins" | Contradicted by the repository (healthy twin separated with AUROC 0.93 to 1.00) | Reworded: remote recordings reject a healthy-conductivity twin but not a slow-conduction twin | Slow-conduction family below |
| 4. Probe budget with an error guarantee | Nothing in the repository | Held-out test | More than 300 probes at 1% timing error |

**Slow-conduction family (solver level).** A twin that reports a fraction b of healthy conductivity through the whole scar conducts through every scar
node. The remote difference (nodes more than 5 mm from the scar, % of the healthy total) is 0.47, 0.63, 0.64, **0.40**, 1.23 and 2.05% for
b = 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, against a 1% timing error of 2.17 ms. The hardest twin to catch is b = 0.4, not the slowest. **Validity: high**
for the solver level; the neural-twin runs confirm the diagnosis flip in all 72 fits of the slow and healthy family, and the alternative twin had a larger
remote error than the reference twin in all 6 comparisons (difference 0.15 to 0.36 percentage points, 0.32 to 0.78 ms; 0 of 6 intervals overlap).

**Why it matters.** The first version of the paper could only say the residual misses a block. It now says why remote data cannot fix it
(a slow-conduction twin differs by under 1% of the activation time) and what would (a recording at the lesion), with a number for the cost.

---

## 5. The twelve misalignments (Misalignment_fixes.md)

| Fix | Misalignment | What was done | Result |
| --- | --- | --- | --- |
| 0 | Numbers had no common rule | Every entry in `paper_numbers.json` has a status (primary, exploratory, supplement) and a source file; `scripts/check_paper_numbers.py` enforces it | 31 sections pass |
| 1 | The 29-probe result (designed after seeing the first) risked being the headline | Version 1 (fixed beforehand) is primary: **more than 300** probes; Version 2 (29) is exploratory | Abstract and Results say "more than 300" |
| 2 | Raw probe results only in logs | Raw files stored with checksums | Logged numbers match (0.167 power with 15 probes, 29 for Version 2) |
| 3 | Timing-error conversion uncited | Cantwell 2015 could not be read in full, so no value is invented; the sentence is flagged | **Not closed**: needs the authors |
| 4 | Conduction velocity from a different script | `la_sim_maps.py` run as written | 0.803 of healthy (paper: 0.80) |
| 5 | A new error metric replaced the old one | The paper's `d_relative_error` restored | 0.414 (true field) and 0.664 (alternative); patch overlap 0.607 against 0.000 over 6 seeds |
| 6 | Geometry rule tied to T = 15 | Rule: inactive cells inside the patch at T = 60; the old T = 15 label kept as a column | The four paper geometries have 2,008, 1,268, 2,002 and 1,436 inactive cells at T = 60 (the guide's 308 is the radius-0.20 candidate, which is not one of the four and did not flip the diagnosis in its one seed) |
| 7 | One seed per geometry | 8 seeds for each of the four | All four flip in 8 of 8 seeds |
| 8 | "Remote recordings cannot see the slow twin" was wrong | Reworded: they separate on average, but the difference is below the 1% timing error | See section 4 |
| 9 | "Twin error exceeds the signal" without naming the network | Only the MLP does (0.458% against 0.40%); both KANs are below (0.354% and 0.364%) | Named in the text |
| 10 | No backup | Git bundle of the branch, and results stored in 20 MB parts on GitHub | Backup of `results/` to a second place is still the authors' task |
| 11 | Ensemble Kalman and channel scar not run | Both run on Kaggle | Ensemble Kalman interval separates block from slow conduction in only 6 of 18 conditions; channel scar leaves the remote difference at 0.07 to 0.60% (below 1%) |
| 12 | Data statement, checkpoints, journal checks | Statements drafted; 96 twin checkpoints remain in a private Kaggle dataset | Journal status checks are the authors' |

**Validity.** Fixes 0 to 2, 4 to 9 and 11 are high (each has a script output or raw file behind it). Fix 3 is not closed, and Fixes 10 and 12 are
partly the authors'.

---

## 6. The eight implementation phases

| Phase | Done when | Status |
| --- | --- | --- |
| 0 Save and lock | Clean git, tests pass, diagnostic prints B = 0.995 | Done; branch `corrections`, then merged to `main` as PR 2 |
| 1 Definitions and missing numbers | Every number in the guide is in the numbers file | Done (remote difference defined as nodes more than 5 mm from the scar, divided by the healthy total) |
| 2 Neural twins, slow family | 96 fits | Done (3 networks x 8 seeds x 4 fields) |
| 3 Probe budget, held out | Table of probes against timing error | Done; more than 300 at 1%; with 2 mm or 5 mm position error no placement reached 95% power |
| 4 Baselines and variation | Two or more baselines and ten atria | Done: the conductivity sweep picked the twin's own reported conductivity in all 48 fits at b = 0.2 and 0.4 and left a residual contrast near 1 (group means 0.93 to 1.31), seed ensemble, ensemble Kalman, channel scar; ten atria median remote difference 0.72% (0.26 to 2.78%), 8 of 10 above the FiberNet atrium's 0.40% |
| 5 Figures and tables | Every figure made by a script from a saved file | Done |
| 6 Rewrite the manuscript | Old-value search finds nothing | Done on the real LaTeX source; search finds 0; **not compiled** |
| 7 Statements and archive | DOI works, authors approve | Statements drafted; DOI and approvals are the authors' |
| 8 Earlier submissions | Confirmations received | **Not started**; blocks submission |

---

## 7. The GPU revision (seven robustness checks)

These tested whether the main result depends on the model, the mesh or the data. Four of them changed what the paper says.

| Check | Question | Result | Changed the paper? |
| --- | --- | --- | --- |
| Fix 1 | Do twins trained with the physics terms behave the same? | Residual contrast: reference 5.20 [4.68, 5.73], fixed 22.94, adjusted 1.51 [1.33, 1.68]; the adjusted twin was flagged in 0 of 8 seeds | No (conclusion confirmed) |
| Fix 4 | Is the 0.40% remote difference a mesh or time-step artefact? | 0.40, 0.45, 0.48% at 1.09, 0.55, 0.27 mm; blocked area 232, 249, 196 mm2; all alternatives conduct; stays below 1% for b up to 0.4 (at most 0.83%) but not for b = 0.7 (at least 1.13%) or 1.0 | **Yes**: the abstract says "0.40 to 0.48%"; Limits state the mesh dependence |
| Fix 5 | Does the blind spot survive when the data come from a different model? | With a human atrial cell, finer mesh and fibre error, a true block was called conducting with confidence in 99 to 100% of repeats at 300 probes; the model mismatch (3.5 to 7.0 ms) exceeds the signal (0.04 to 0.14 ms) | **Yes**: the probe budgets are best-case figures |
| Fix 5b | Does a more flexible twin close it? | Called conducting in 88 to 95% (no correction fields), 53 to 56% (10 fields) and 10 to 18% (40 fields) at 300 probes; with 10 fields a conducting scar is called a block in 31 to 35% of repeats | **Partly**: the twin's "conducting" calls fall, but it calls slow tissue a block about as often as real block (mean gap at most 0.05 at 5, 10 and 15 degrees; Revision 2 re-reading), so it has not learned to tell them apart. Correction: an earlier draft of this row implied the flexible twin recovers much of the block; it does not |
| Fix 6 | Same on a plane with a human atrial cell? | Remote difference 0.25 and 0.23% at b = 0.4, below 1% | No |
| Fix 7a | Can a uniformly slow scar imitate a patchy one? | Matches remotely to within 0.4 to 0.9 ms at best | No |
| Fix 9 | Does it hold on clinical maps? | Remote difference below the recorded scatter in 6 of 7 maps (not P1, a scar covering about a third of the atrium) | Added as exploratory |

**Reproducibility.** The rerun of Fixes 4, 5, 5b, 6 and 7a reproduced the first run with a maximum absolute difference of 0 across every JSON key.

**Fix 9 took five attempts**, each fixing one real defect: the VTK reader (meshio could not read the files), a time step that collapsed to 0 on degenerate triangles
(a 12-hour timeout), isolated nodes giving a nan step bound, thin triangles that still collapsed the bound (1 of 7 maps ran), and P6 and P7 whose earliest-activation
site lies inside the scar so the blocked run never reached the rest of the atrium (NaN). The final run simulated all 7 maps; P6 and P7 are paced from outside the scar, and
that is recorded in the data and the paper. Each failed attempt is kept in `results/kaggle_revision/fix9_attempt*/`.

---

## 8. How valid is it, and how much better is the research

**What now supports the findings**
- Both code errors were corrected and the planar and atrium runs repeated; the corrected values match an independent refit to the last digit.
- Numbers reproduce: the revision rerun matched exactly, and the guide's own check reproduced the old T = 15 count (4,854) with the old equation, so the change to 2,008 is explained rather than assumed (I did not rerun that old-equation check myself).
- Every printed number has a source file and a status, enforced by a script; the primary probe result was fixed before it was run.
- Results that weaken the story were kept in the paper (mesh dependence, the flexible twin, one clinical map above its scatter, 1 of 7 maps needing a pacing fallback).

**Where the research is stronger than before**
1. The headline is now defensible under a reviewer who reads the code, because the equations and tensors agree.
2. The block is quantified honestly: 2,008 cells (39%) instead of 4,854, with a grid check.
3. The paper no longer overclaims in either direction: it says remote recordings separate the twins only on average, and gives the probe cost (more than 300).
4. It now has an answer to "what would confirm a block": a recording at the lesion, supported by a simulated amplitude result and tested against a patchy scar.
5. Five baselines, ten patient shapes, a second ionic model and a different-model test show where the claim stops holding.

**Limits that remain (not hidden)**
- All activation times are simulated; the clinical maps supply only the scar and a noise estimate and are exploratory (isotropic conductivity, one voltage threshold).
- The slow-conduction and probe results rest on one atrium and one main scar, with scar size, place and channel variations at solver level only.
- Novelty is judged from a literature search, not proven. Keinan 2026, Mamajiwala 2026 and Cantwell 2015 were not read in full, so comparisons with them are flagged.
- The probe budget assumes independent Gaussian timing errors and is best-case if the model is correct (Fix 5 shows it often is not).
- The statement that the authors verified every result must be true before submission.

**How much better.** I do not give a score; a number would be invented. The measurable changes are in the table of section 1: two code errors removed, one false claim
replaced, every number traceable, and the paper's evidence base moved from one residual result to a result plus a measurement question with a tested answer.

---

## 9. Still open

| Item | Owner |
| --- | --- |
| Compile the PDF (no LaTeX here; a Kaggle compile notebook is planned) | Claude |
| 10 `\AUTHOR` flags in `manuscript/main.tex` (Keinan and Mamajiwala comparisons, Cantwell timing error, ethics and licence of the challenge data, Zenodo DOI, AI-use statement, conclusion's recommendation, word count) | Authors |
| Check the `xiong2021` entry in `references.bib` (written from memory) | Authors |
| Earlier journal submissions: written withdrawal or decision, and disclosure of earlier versions | Authors (blocks submission) |
| Back up `results/` and the 96 twin checkpoints (private Kaggle dataset) to a second place and into the archive | Authors |
| Co-author written approval; Zenodo archive and DOI | Authors |
| The radius-0.20 and x <= 0.30 geometry rule and its wording | Authors |
| Planned fixes 2, 7b and 8 of the GPU revision (probe scaling, LGE scar, misregistered probe): no scripts exist | Authors supply scripts |

---

## 10. Where to find each thing

| Topic | File |
| --- | --- |
| All printed numbers | `results/paper_numbers.json`; checks: `scripts/check_paper_numbers.py` |
| Revision numbers builder | `scripts/revision_numbers.py` |
| Manuscript | `manuscript/main.template.tex` (edit) and `manuscript/main.tex` (generated by `scripts/build_manuscript_tex.py`); checks: `scripts/check_manuscript_tex.py`, `scripts/check_old_values.py` |
| Planar tests and results | `tests/test_conservative_diffusion.py`, `results/kaggle_rerun/` |
| Probe budget | `results/phase3_v1/`, `results/phase3_v2/` |
| Baselines | `results/phase4/`, `results/kaggle_enkf/`, `results/kaggle_channel/` |
| GPU revision and its reruns | `results/kaggle_revision/`, `results/kaggle_revision_rerun/`, `kaggle/` notebooks |
| Large files | `results/LARGE_FILES_README.md` (parts of 20 MB; checksums in `LARGE_FILES_SHA256.txt`) |
| Claim wording and statements | `docs/MANUSCRIPT_CLAIMS.md`, `docs/STATEMENTS_DRAFT.md`, `docs/TIMING_ERROR_CITATION.md` |
