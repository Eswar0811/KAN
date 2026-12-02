# Provenance audit: every "real"/"optical"-labeled number

**Gating task, run before any training or writing** (per this session's
explicit instruction). For each claim: what real quantity actually
entered the computation, and where. If the answer is "only the grid
shape," the claim is relabeled from "validated on real optical mapping"
to "real geometry used; measured tissue values were not."

---

## G5 (the headline): "Real optical-data forgery achieves partial
invisibility, AUROC 0.926->0.89" -- `scripts/phaseA_nullspace_synthetic.py`
`section_a4`

**Trace.** `section_a4` calls `rec = load_processed_recording(recordings[0])`
and uses exactly one attribute of it: `ny, nx = rec.mask.shape` --
`(150, 300)`, the same shape at every one of the 46 Sham recordings
across all 4 frequencies (verified in `docs/PHASE_A7_REALDATA_ROBUSTNESS_
SPEC.md`'s Finding 1). No other property of `rec` (its measured voltage,
its own activation-time map, its own tissue mask's boolean values) is
read anywhere in this function. Separately, `loaded = load_trained_model(...)`
reconstructs `domain`/`D_value`/`params`/the model weights entirely from
`configs/train_mlp_pinn.yaml`, whose `dataset.data_dir: data/generated`,
`tissue_type: homogeneous` is **purely synthetic** (verified in the same
spec's Finding 2) -- the model was never trained on real data, and its
reconstructed domain does not depend on which frequency's config called
it. The synthetic lesion (`_CoAdjustedLesionAdapter`) is injected
entirely in code, at a location/radius computed from `lesion_cfg`
(a config value) and `loaded.domain` (synthetic-derived) -- not from
anything measured in the recording.

**What actually entered the computation, concretely**: the pixel-grid
shape `(150, 300)`, used only to build a coordinate mesh via
`map_grid_to_domain`. Nothing else -- no real voltage, no real
activation time, no real tissue boundary.

**Relabeled claim**: NOT "validated on real optical-mapping tissue."
Correctly: **"evaluated on a real acquisition's grid geometry; the
underlying twin, the propagating field, the injected lesion, and the
ground truth are all synthetic."** The 0.926/0.89 numbers describe a
synthetic-substance forgery construction wearing a real domain's pixel
dimensions -- not a demonstration on real tissue.

---

## D3: "Design rule transfers to real optical-mapping data" --
`scripts/run_phase4_optical_design_rule.py`

**Trace -- this one is different, and genuinely uses real values.**
`evaluate_recording()` sets `act_true = recording.activation_map` --
the recording's own measured activation-time map (from
`activation_map.npy`, computed upstream from real recorded voltage
during Stage 10A preprocessing) -- and computes `true_block =
block_region_mask(act_true) & recording.mask` using the recording's own
real tissue mask (`mask.npy`, real boolean values this time, not just
`.shape`). `false_block_rate(pred_block, true_block, recording.mask)`
then compares the MODEL's predicted block pattern against this REAL
measured ground truth, restricted to real tissue pixels. This is a
genuine real-data comparison: the "false block rate" literally measures
whether the model predicts non-activation where the real tissue's own
measured signal shows it actually activated.

**So D3's real-data provenance is sound** -- but its CONCLUSION is
independently invalid for a different, already-established reason
(Step 1 of this session, `results/phase4_optical/check2_report.md`):
naive (G=3) is `garbage_undertrained` (rel_l2_V~0.65 against its OWN
synthetic training reference, confirmed before it ever touches real
data) -- it "never activates anywhere," so `false_block_rate=1.0`
regardless of what the real tissue looked like. **Two independent
findings, not to be conflated**: (1) the real-data comparison itself is
methodologically sound (real values genuinely enter and gate the
metric); (2) the specific naive-vs-matched result reported is an
artifact of training budget, not evidence the design rule transfers to
real tissue. `docs/CLAIM_LEDGER.md` row D3 already reflects (2); this
audit confirms (1) does not rescue it -- a sound real-data metric
computed on an undertrained model still produces an uninformative
number.

---

## D5 (EDGAR / MICCAI): brief note, not re-audited in depth

Already self-flagged by this project's own reports, consistent with
this audit's standard rather than contradicting it: EDGAR is labeled
"a transfer-robustness indicator, not validated inverse accuracy"
(discards 20.1% variance in its own 3D->2D projection); MICCAI is
"geometry/topology only" with voxel spacing "unrecoverable" and mesh
scale a "heuristic guess." Neither is used by `section_a4` or any
claim in this security paper's own chain (G3-G6) -- out of scope for
this specific audit's gating purpose, noted for completeness only.

---

## Decision (per the pre-committed logic, applied now that the audit is in)

G5's audit returned **geometry-only**. Per the pre-agreed framing rule:
**this security paper's result is a synthetic result** -- the theorem
(G3) + the seed/geometry-robust numeric demonstration (G4) + the
measured backdoor gauge-proximity result (G6) are the rock-solid core,
none of them touched by this finding (all three are synthetic by
construction and were never claimed otherwise). Real data becomes **one
honest limitations paragraph**, not a headline validation claim --
completely defensible for a mechanism paper, and more defensible than
the previous framing, which implied more than the construction actually
demonstrated.

The seed sweep already spec'd in `docs/PHASE_A7_REALDATA_ROBUSTNESS_
SPEC.md` still runs (Step 3, this session) -- reframed honestly as
testing the noise-stability of the geometry-only construction's own
behavior, not as "real-tissue validation." Its results belong in the
limitations paragraph, scoped to exactly what they are: does a
synthetic forgery, evaluated on a real acquisition's grid shape, behave
consistently across training seeds -- not whether real tissue confirms
the mechanism.
