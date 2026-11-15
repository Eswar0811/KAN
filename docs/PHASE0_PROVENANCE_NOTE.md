# Phase 0 — Substrate Provenance Note

Verified by direct inspection (code, on-disk results, git state), not by
re-running the full pipeline. Where a claim rests on a JSON/MD file's
contents rather than something I re-executed myself, it's marked so.

## 1. Solver substrate — CONFIRMED

| Check | Status | Evidence |
|---|---|---|
| `mode="reflect"` applied | **CONFIRMED** | Hardcoded in `laplacian_no_flux()`, `src/solvers/mesh_utils.py:28` (`np.pad(field, pad_width=1, mode="reflect")`), called from `aliev_panfilov_fd.py:128`. Not a config toggle — it's the only mode the solver has. `data/generated/run_summary.json`: `"data_version": "v2_reflect"`, `"solver_versions_found": ["1.1.0"]`. |
| Convergence order ≥ 1.9 | **CONFIRMED, on record + regression-gated** | `results/reference_solver_revision/solver_correction_verification.json`: reflect mode order=**2.022**, legacy edge mode order=0.986. `tests/test_solver_convergence.py:33` hard-gates `MIN_ACCEPTABLE_ORDER = 1.9` as a standing (re-runnable) pytest, not just a one-off log. |
| Invalid datasets regenerated after fix | **CONFIRMED** | `data/archive/generated_v1_preStage8.8/INVALIDATED.md` (mode=edge, order 0.99) superseded by `data/generated/` (mode=reflect, order 2.02). File timestamps corroborate the sequence (v1 files ~4h before v2 files, same night). Git: tag `data-v2-reflect` (2026-08-02, message "Phase 0 complete: data-v2-reflect"), commit `db1a60c` "Phase 0: close the solver-fix/oracle/versioning/provenance gaps" — **a prior session already ran this exact check and tagged the result.** |

## 2. "Figure 1" is not a single canonical artifact — first finding, not a formality

**Correction (found while planning Phase 1, below):** `scripts/run_phase3_
design_rule.py`'s `make_figures()` titles its plot literally `"Figure 1:
spurious-failure rate vs D, naive vs matched grid"`
(`results/phase3_design_rule/figures/fig1_spurious_failure_vs_D.png`) — a
fourth candidate this section missed on first pass, and the one actually
being hardened in Phase 1. Its cases are exactly Phase 4's homogeneous
D=[1.0,0.3,0.1] and ischemic r=[0.32,0.4] instances (§3) — so its FEM-gate
status is whatever §3 says, now updated with real (not hypothetical)
numbers. The three candidates below remain accurate for what they are, just
not the one that turned out to matter most.

`docs/PAPER_SKELETON.md` (374 lines) never numbers a figure. At least three
more non-identical candidates exist; each is evaluated separately below
rather than assuming one:

| Candidate | Track | FD cases behind it | FEM-gate status |
|---|---|---|---|
| Phase2A scaling curves (`docs/PHASE2A_PILOT_REPORT.md:76`, `results/phase2a_analysis/figures/`) | KAN scaling-law | `data/generated`'s `{tissue_type:ischemic, block_present:true}` = `BLOCKS_PARAMS` (D=0.0002/0.0003/0.00025, r=0.32/0.3/0.31) | **PASSES — cases match certified registry exactly** (3/3 `v2_ischemic_blocks_*` entries, see §3) |
| `figure1_clean_vs_triggered_activation.*` (`scripts/phase2_backdoor.py:300-340`) | PhysBDD backdoor security | Homogeneous FD tissue (`src/security/backdoor.py:175`) | **NO GATE COVERAGE — homogeneous cases are entirely absent from the FEM-crosscheck registry.** |
| Per-track `1_*.png` (`paper/figures/{edgar,miccai,optical_mapping,certificate_auroc}/figures/`) | Real-data tracks | EDGAR/MICCAI/optical are real recordings (no FD/FEM comparison applies by construction); `certificate_auroc` reuses `data/generated` instances | Same coverage as row 1 for the `data/generated` subset; real-data figures are N/A to this gate, not failing it. |

**Disqualification, per the stated accept rule** ("if any Fig-1 case never
passed the FEM gate, it's disqualified until it does"): the
backdoor-track Figure 1 is **disqualified** until its homogeneous FD cases
get a crosscheck entry. The KAN-track Figure 1 is clear.

## 3. Phase 4 — RE-RUN at its own (D, r) values (`scripts/run_phase4_fem_gate.py`)

Previously: neither Phase 4 track had any registry coverage at its actual
(D, r) values. **Now re-run** — added `PHASE4_ACTUAL_CASES` to
`src/evaluation/solver_crosscheck.py` (homogeneous D=[1.0,0.3,0.1];
ischemic r=[0.32,0.4] @ D=0.00025, tanh interface, matching
`run_phase3_design_rule.py`'s own values exactly) and ran `crosscheck()` on
all 5 (`results/solver_crosscheck/phase4_gate_results.json`,
`phase4_gate_report.md`):

| case | fd_blocked | fem_blocked | final_rel_l2 | mid_rel_l2 | passes (official) |
|---|---|---|---|---|---|
| homogeneous D=1.0 | False | False | 0.0000 | **0.0042** | True |
| homogeneous D=0.3 | False | False | 0.0000 | **0.0742** | True |
| homogeneous D=0.1 | False | False | 0.0000 | **0.1834** | True |
| ischemic D=0.00025, r=0.32 | True | True | 0.0000 | **0.3525** | True |
| ischemic D=0.00025, r=0.4 | True | True | 0.0000 | **0.4417** | True |

**5/5 "pass" on the official (final-frame) metric — but §4 below is now
CONFIRMED, not just flagged, and it overturns 4 of these 5.** `mid_rel_l2`
(this follow-up's supplementary mid-activation-frame diagnostic) exceeds
the stated `0.05` tolerance for every case except D=1.0, worst at the two
ischemic cases (0.35, 0.44 — 7-9x the tolerance). Read plainly: **the
official gate result for D=[0.3, 0.1] and both ischemic radii should NOT be
trusted as evidence of real FD/FEM field agreement during propagation** —
only `block_agrees` (which does hold, 5/5) and D=1.0's field agreement are
actually solid. `phase4_adaptive_realdata.py` (backdoor track): homogeneous
FD cases share the same gap (not separately re-run here, same D values);
real optical-recording cases have no FD/FEM comparison by construction
(N/A, not a failure).

**Bottom line for Phase 4/Figure-1 provenance**: block-classification
agreement (blocked vs not) is solid across all 5 cases. Quantitative field
agreement is only solid at D=1.0. Any downstream claim resting on the FEM
gate's `rel_l2<0.05` plank at D=0.3, D=0.1, or either ischemic radius is
currently unsupported and needs a real (non-quiescent-frame) re-check
before being cited — which is exactly what Phase 1's F1.3 (FEM-oracle
front-arrival-time L2) will do properly, via activation-time maps rather
than a single raw-field frame.

## 4. Quiescent-final-frame flag — CONFIRMED, not just suspected

`crosscheck_results.json`'s `rel_l2=0.0` for every one of the 7 original
cases, and now all 5 Phase 4 cases too, is exactly the failure mode
predicted: `src/evaluation/solver_crosscheck.py:143-146`'s `rel_l2()`
returns exactly `0.0` on a near-zero-denominator (near-quiescent) field, and
every case uses `t_total=250.0`, well past this project's own AP model's
~37-time-unit active window. §3's `mid_rel_l2` column above directly proves
this is live and, for 4/5 Phase 4 cases, large enough to flip the verdict.
**The `rel_l2<0.05` criterion, as currently wired into `crosscheck()`, is
not measuring what it claims to for any propagating case** — only
`block_agrees` is currently trustworthy from this gate. Not fixed here
(fixing `crosscheck()` itself, e.g. comparing at a computed mid-activation
frame instead of the final one, is a `src/evaluation/solver_crosscheck.py`
change with its own blast radius on the *original* 7-case certified
registry — out of scope for a re-run at new (D, r) values, flagging for a
separate task).

## 5. DATA_VERSION, hashes, tag, lockfile

| Item | Status |
|---|---|
| `DATA_VERSION` | **CONFIRMED** — `src/solvers/version.py:22` (`"v2_reflect"`), enforced at load time (`src/utils/dataset.py:23,53-62`), present in every generated dataset's `run_summary.json`. |
| Per-file hashes | **CONFIRMED for tagged-commit artifacts** — SHA-256 checksums in every `run_summary.json`; `results/artifact_registry.json` (390 entries: datasets/configs/reports/checkpoints) with sha256+git_commit+created_at. |
| Git tag | **EXISTS** — `data-v2-reflect`, `v1.0.0`. |
| Lockfile | **CONFIRMED, real** — `env/requirements.lock`, exact pins (e.g. `torch==2.12.0`). |

**Working-tree divergence (second first-class finding):** `artifact_registry.json` entries carry only 2 distinct `git_commit` values, both from early commits, far behind current `HEAD=db1a60c`. The tree is currently **dirty**: 1 modified tracked file (`src/models/bspline_kan.py`) + 34 untracked files/directories, which is essentially all of Phase 2–6's scripts, docs, and results (including this session's own Phase 6 ablation scripts). **None of that has a hash or commit binding in the registry.** The tag/hash provenance is solid for the raw datasets as of `db1a60c`; it does not extend to any downstream artifact produced since — including whatever currently feeds Figure 1 or Phase 4 in practice. Commit the tree (or at minimum re-run the artifact-registry writer) before treating current figures as provenance-complete.

## Bottom line

Solver substrate (mode, convergence order, regeneration): **clean.**
Figure 1 identity: **resolved — `results/phase3_design_rule/figures/
fig1_spurious_failure_vs_D.png` (`run_phase3_design_rule.py`), the one
Phase 1 hardens.** Its FD instances: **block-classification agreement
confirmed at all 5 (D, r) values re-run; quantitative field agreement
(`rel_l2<0.05`) only actually holds at D=1.0 — D=0.3, D=0.1, and both
ischemic radii "pass" only because of the quiescent-final-frame artifact,
now confirmed, not a clean gate pass.** Hash/tag provenance: **real but
stale — doesn't cover anything generated after the last tag**, which today
means most of the project, including this note's own new scripts and
results. Phase 1's F1.3 (FEM-oracle front-arrival L2 via activation-time
maps) is the right fix for the quiescent-frame problem and should be read
as also closing this gap, not just adding a companion metric.
