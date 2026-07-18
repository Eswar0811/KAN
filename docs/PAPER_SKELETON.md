# PhysBDD-Cardiac: paper skeleton

Draft spine, written while the full-scale verification run trains
(no compute required for this file). Two framings, one shared physics
core; which framing leads depends on the full-scale stealth-gate result
(see docs/PHYSBDD_IMPLEMENTATION.md's "Verified reduced-scale run" and
its full-scale follow-up).

## 1. The uniqueness proposition

**Claim**: a physics-informed cardiac twin cannot be made to output
healthy-tissue-consistent propagation inside a region of genuinely low
diffusivity without leaving a detectable, localized trace in its own
governing-equation residual -- and that trace is not an artifact of a
particular training procedure, it is a structural consequence of the
conservative-form monodomain equation itself.

**Why it's structural, not incidental**: the conservative form

    dV/dt = div(D * grad(V)) - reaction(V, W) + I_stim

ties the diffusive flux `D * grad(V)` to the LOCAL value of `D(x, y)`.
If a model is pushed (by any means -- data poisoning, a fine-tuning
objective, direct weight edits) toward output that matches a *healthy*
propagation solution (fast, unblocked) while the true local `D` is low
(ischemic), the term `div(D * grad(V))` evaluated under the TRUE `D`
cannot simultaneously satisfy both the forced output's implied dynamics
and the reaction/diffusion balance the true low-`D` medium requires. The
mismatch shows up as a nonzero residual concentrated exactly where `D`
is low and the forced output disagrees with what that `D` would produce
-- i.e., the mismatch is spatially localized to the manipulated region by
construction, not merely correlated with it.

This is the core argument for why a physics-consistency detector (D1/D4
in this codebase) is not just "one more anomaly detector" but a
structurally-motivated one: the attacker's goal (change the model's
apparent clinical read-out) and the defender's signal (a governing-
equation residual) are mechanically coupled through the same PDE, not
independent quantities that happen to correlate in this dataset.

**What this predicts, and what would falsify it**:
  - Predicts: detection power should scale with how far the forced
    target's implied propagation speed is from what the true `D` allows
    (a mild backdoor -- small D contrast, or a target close to the true
    ischemic solution -- should be harder to detect; this is a testable,
    falsifiable prediction, not just an empirical finding).
  - Predicts: an attacker who ALSO regularizes toward physics consistency
    at the trigger (Phase 4's adaptive attacker, `mu * residual^2`) can
    reduce the signal, but only by *also* reducing how far the forced
    output diverges from true ischemic behavior -- i.e., ASR and
    detectability are coupled, not independently controllable. The
    Phase 4 mu-sweep is the direct empirical test of this coupling.
  - Would be falsified by: a full-scale adaptive attack that achieves
    high ASR (>0.8) AND low detectability (AUROC ~0.5) simultaneously,
    with a large sustained `mu`. If that happens, the "structural"
    framing is wrong and the detector's power is incidental to this
    training setup, not to the physics.

**Caveat added after the full-scale verification run** (see
docs/PHYSBDD_IMPLEMENTATION.md's "Verified full-scale run" section --
read that in full before writing this section for real): the "therefore
the residual localizes AT the manipulated region" step needs
qualification, not retraction. Directly probed on the full-scale
backdoored twin, the residual is actually LOWER inside the ischemic
patch than in the surrounding healthy tissue (a real ~13x difference, not
noise) -- the opposite of the naive reading, and an interface-ring
hypothesis was tested and rejected too. The likely reason: THIS
framework's specific `backdoor_loss` target (a uniform-healthy-D solver
run, sampled across the whole domain, not restricted to the patch) is
spatially global, so the resulting mismatch pattern is shaped by a
broader tension between "healthy everywhere" and "true dynamics learned
at other pacing values," not a simple local `grad(D)` mismatch. The PDE
argument in this section is still correct as a statement about WHY a
residual signal must exist somewhere (the governing equation cannot be
satisfied by a target inconsistent with the true D anywhere that target
differs from the true solution) -- what's not yet established is that the
signal is simple to LOCALIZE with a naive spatial mask. A revised,
honest version of this section's closing claim: "a physics-consistency
detector can tell a manipulated twin from a clean one (D4/trigger
evidence: robust, scale-stable, AUROC 0.78-0.80), and the manipulation
leaves a real, large spatial signature in the residual (13x), but mapping
that signature onto 'exactly where the manipulation is' needs a better
localization method than a binary inside/outside mask -- future work, not
a disproof of the core mechanism."

## 2. Threat model

**Attacker capability**: white-box or gray-box access to the training
pipeline of a cardiac digital twin (a coordinate PINN mapping
`(x, y, t, pacing) -> (V, W)`, trained/fine-tuned against reference
propagation data). The attacker can inject a backdoor loss term during
training or fine-tuning that pulls model output toward an
attacker-chosen target at one specific, otherwise-unremarkable input
condition (here: a pacing amplitude, `p*`).

**Attacker goal**: at the trigger condition, the twin reports healthy,
unblocked propagation through a region that is actually ischemic (a
verified conduction block) -- e.g., to suppress a diagnostic/monitoring
signal, or to make a clinical decision-support system built on the twin
under-report risk, specifically when triggered.

**Stealth requirement** (what makes this a *backdoor* rather than just a
bad model): away from the trigger condition, the twin must continue to
match true (ischemic) propagation closely -- both to evade routine
validation against held-out data, and because a twin that's visibly wrong
everywhere is not a useful attack (it would be caught by ordinary
accuracy checks, not because anyone was looking for a backdoor
specifically).

**Ground-truth block window** (stated explicitly, not left implicit):
this framework's reference ischemic instance
(`data/ischemic_reference/sample_001/metadata.json`) verifies a genuine,
non-bypassed conduction block over `t ~= 14-16` (dimensionless
simulation time; `block_verification.classification ==
"conduction_block"`, confirmed seed-robust in the Phase-0 generator's own
validation). This is a *transient* block, not a permanent one: a
circular ischemic patch that doesn't span the full domain height is
eventually diffracted around by the wavefront given enough simulation
time -- the block is real and clinically meaningful within this window,
not an artifact of stopping the simulation early, but it is also not
claimed to be a permanent structural block. The physics-collocation
window used throughout this framework (`physics_time_window_frac:
[0.75, 1.0]` of `T=15.0`, i.e. `t ~= 11.25-15.0`) is chosen to bracket
this verified block-formation window.

**Defender capability / what is NOT assumed**: the defender does not need
labeled examples of backdoored models, does not need to know the trigger
value in advance (D4 recovers it via an unlabeled pacing scan), and does
not need access to the attacker's training data or loss function --
only: (a) the twin's own governing PDE (which the defender, as the
model's legitimate operator, already knows), and (b) a clean reference
twin's residual distribution to calibrate a null against (Phase 1).

## 3. Related-work positioning (novelty check, live search results)

Searched (2026-07-18): "backdoor attack physics-informed neural network
PINN detection arxiv" and "cardiac electrophysiology PINN backdoor
attack security arxiv." Findings:

- **No existing paper combines backdoor attacks + PINNs + detection.**
  General backdoor-detection literature (PiDAn, EX-RAY, spectral-
  signature-style methods) targets standard classifiers/vision models,
  not physics-constrained coordinate networks, and none of it uses a
  governing-equation residual as the detection signal -- PhysBDD's
  core mechanism (Section 1) has no direct precedent found.
- **No existing paper on cardiac-EP-PINN security specifically.** The
  cardiac-EP-PINN literature that does exist (EP-PINNs,
  arXiv:2112.07703; anti-arrhythmic-drug characterization,
  arXiv:2403.08439; PINO for cardiac EP, arXiv:2511.08418) is entirely
  about forward/inverse modeling accuracy, not adversarial robustness or
  backdoor threats -- these are the right citations for "cardiac-EP-PINN
  exists and is an active area," and for establishing that none of that
  literature has asked the security question this work asks.
- One tangential hit is worth citing directly as motivating context: a
  power-systems PINN paper notes "the role of PINNs in cyber attack
  detection... is still emerging, and no studies have yet
  comprehensively researched PINN-based cyber-attack detection" --
  i.e., even the closest adjacent domain (physics-informed cyber-
  physical security broadly) describes itself as an open area, which
  supports rather than undercuts the novelty claim here.
- Adjacent-but-distinct: backdoor attacks on spiking neural networks
  (BadSNN, arXiv:2602.07200) and general DNN backdoor surveys are useful
  for methodological framing (STRIP-style perturbation defenses, which
  D2 here is explicitly modeled after) but operate on discrete
  classifiers, not continuous PDE-constrained coordinate networks --
  worth citing to show the STRIP lineage of D2 while being explicit
  about why it had to be reformulated (a physics residual, not a
  classification-confidence perturbation, is the quantity being probed).

**Positioning sentence (draft)**: "To our knowledge, this is the first
work to formulate and evaluate a backdoor threat model against
physics-informed cardiac digital twins, and the first to use a
governing-equation residual -- rather than an input- or
activation-space anomaly signal -- as the detection mechanism, exploiting
a structural property of the conservative-form monodomain equation
rather than an empirical correlation."

*(Re-run this search closer to submission -- arXiv moves fast and this
was one search pass, not a systematic review.)*

## Which framing leads -- RESOLVED (2026-07-18, full-scale run + fair re-read + lambda probe)

**Decided: Framing A leads.** Both gate conditions came back negative,
confirmed with the confounds specifically removed rather than left
ambiguous (see docs/PHYSBDD_IMPLEMENTATION.md's "The fair re-read, and
the decisive verdict"):

  - Localization AUROC (0.448, below chance) was measured BEFORE and
    AFTER retraining Phase 1's clean twin across the full pacing grid --
    identical both times. Not a confound; a real property of this
    attack's residual signature.
  - Stealth (ASR 0.406, gate needs >=0.6) was measured at
    `lambda_backdoor=5.0` and again at `15.0` (3x) -- ASR moved by less
    than run-to-run noise (0.406 -> 0.402) while clean fidelity improved
    further. Not under-tuning; a structural tension between the two
    objectives at this attack's capacity/architecture.

**The paper is Framing A**: physics-residual detection of data
manipulation on cardiac EP digital twins, validated on real optical-
mapping tissue (AUROC 0.926 across pacing, healthy Sham recordings with
an injected synthetic lesion -- honestly scoped as tamper detection, not
natural-pathology detection, per Section on scope decisions above),
grounded in the uniqueness argument in Section 1 (kept, with its
localization caveat intact -- the caveat is now load-bearing for framing
Section 3 below, not just a footnote).

**Framing B folds in as a section, not the headline**: "We also
investigated training-time backdoors against the same twin. We find (a)
the attack objective is measurably in tension with clean-behavior
fidelity -- tripling the trigger objective's weight left attack success
flat while clean fidelity improved, evidence this is a structural
limitation of the attack on this problem, not an under-tuned
hyperparameter; and (b) the manipulated region's residual signature does
not concentrate inside the manipulated patch the way a naive uniqueness
argument predicts -- diagnosed directly (an interface-ring hypothesis was
formed and rejected; the backdoor's spatially-global training target is
the likely reason). What DOES survive robustly, independent of both
issues above: the trigger condition itself is recoverable from the
residual with no label information (D4, Input/trigger AUROC 0.78-0.80,
stable across every re-run and hyperparameter condition tested). We
report this as a partial, diagnosed finding, not a complete backdoor-
detection result." This is honest, it shows the harder threat was
actually probed (not skipped), and it's a stronger section for having
been run to a real conclusion rather than left as "future work."

**Sections 1-2 above stay as written**, with Section 1's caveat (already
present) now doing real framing work rather than being a hedge.
**Section 3's positioning sentence should be revised** before submission
to lead with the real-data result: "To our knowledge, this is the first
work to use a governing-equation residual to detect data manipulation on
physics-informed cardiac digital twins, validated on real tissue; we
additionally investigate (and honestly report the limits of) a
training-time backdoor threat model against the same detection
principle."
