# PhysBDD-Cardiac: paper skeleton

Draft spine. **Headline framing (Phase A, decided): the limit result.** The
paper's contribution is a *structural limit* of physics-residual detection --
a class of forgeries (self-consistent, gauge-co-adjusted `(V, D)` pairs) that
provably live in the residual operator's null space and are therefore
invisible to any physics-consistency detector, however tuned -- together with
the constructive defense that follows from naming the kernel. The residual
detector's *success* against naive tampering (Sections 1-2; the synthetic
leg's AUROC ~0.99, `docs/RESULTS_NARRATIVE_EVIDENCE_FIRST.md` Sec. 1 -- NOT
the 0.926 figure, which is the geometry-only construction's own naive
endpoint, see A4 below and Sec. 4 of the results narrative) and its
*provable failure* against gauge-consistent forgery (Phase A)
are two faces of the same PDE structure; the paper reports both. See
docs/NULLSPACE_THEORY.md for the existence proof (Phase A0) and
scripts/phaseA_nullspace_synthetic.py for the explicit construction (A1-A4).

## 0. The limit result (Phase A) -- what leads

**Claim.** Define the monodomain residual operator `R[u; theta]` (state
`u=(V,W)`, gauge `theta` including the diffusivity field `D(x,y)`) and a
clinical readout `Phi[u]` (conduction velocity / block presence). A
physics-legal forgery is a perturbation `(eta, xi)` of state and gauge with
`R[u+eta; theta+xi] = 0` (residual-invisible) and `Phi[u+eta] != Phi[u]`
(diagnosis changed). The forgery set
`F = { (eta,xi) : L_u eta + L_th xi = 0, Phi' eta != 0 }`
(linearized) is **nonempty for monodomain**, because the gauge-sensitivity
operator `L_th xi = -div(xi grad V*)` is a transport operator along
`grad(V*)` and is solvable for the compensating `xi` wherever the wavefront
has a gradient -- so almost any diagnosis-changing state fake can be made
residual-invisible by co-adjusting the unobserved `D`. Proof in
docs/NULLSPACE_THEORY.md Sections 3-4.

**Evidence (Phase A1-A4), single reference instance, residual-engine faithful:**
  - *Construction (A1).* One explicit forgery vs a naive state-only tamper
    that changes the *same* diagnosis (block True->False). They differ in
    nothing but the claimed `D`.
  - *Blindness (A2).* Naive tamper: residual fills the manipulated patch,
    localization AUROC ~0.99. Null-space forgery: residual flat, in-patch
    residual ~0.1x the surrounding tissue and ~12x below the naive tamper at
    the identical points -- at/below the clean-tissue floor. Same faked state,
    opposite detector outcome. **These are seed=0 point estimates**; the
    seed/geometry sweep (`results/g4_seed_geometry_sweep/report.md`) confirms
    both ratios noise-stable (95% CI excludes the no-effect line across 8
    seeds: `ratio_forgery` 0.072 [0.046,0.097], `ratio_drop` 24.4x
    [13.1,35.6]) -- cite the swept numbers as the robustness claim, this
    bullet's numbers as the single-instance illustration.
  - *Boundary (A3).* Gauge sweep: in-patch residual falls ~20x from the naive
    claim to the consistent gauge, below the clean floor. Budget curve: with
    no co-adjustment the forgery sits at the floor (caught); a full
    co-adjustment drops it an order of magnitude under (invisible). The
    crossing is the recoverable/blind boundary. **Also seed=0**; swept mean
    49.5x [26.3,72.8] (same report as above), and metric-definition-checked
    independently (`results/g8_metric_reconciliation/report.md`: 11.5x
    whole-domain / 20.7x in-patch-restricted, both large).
  - *Real-geometry leg (A4) -- RECLASSIFIED, provenance audit
    (`docs/PROVENANCE_AUDIT_REALDATA.md`).* Not "real optical-mapping
    tissue": the audit traced every quantity `section_a4` uses and found
    only the recording's pixel-grid SHAPE (150x300) enters the
    computation -- the twin, the propagating field, the injected lesion,
    and the ground truth are all synthetic (the model is trained purely
    on `data/generated`, never on real data). Correct description: "a
    synthetic forgery construction evaluated on a real acquisition's grid
    geometry," not a real-tissue demonstration. The naive-lesion-localized
    (AUROC 0.926) vs. co-adjusted-partial-reduction (~0.89) numbers stand
    as measurements of that synthetic-substance construction, seed-swept
    for noise-stability (`docs/PHASE_A7_REALDATA_ROBUSTNESS_SPEC.md`) --
    report in the paper's limitations section, not as a headline
    real-data validation. **The synthetic leg (A1-A3)**, where the fake
    sits exactly on the solution manifold under a genuinely known `D`,
    **is this paper's actual demonstration**; A4 no longer carries
    "real-data" weight it cannot support.

**Why this is the contribution and not a negative result:** it converts the
two "failures" of the earlier backdoor framing (localization AUROC 0.448
below chance; stealth/detectability coupling) into one positive structural
statement (Section "Which framing leads" and NULLSPACE_THEORY Section 7), and
it comes with a constructive defense (Section 5 below) rather than ending in
doom.

---

*Below: the original two-framing spine, retained. Sections 1-2 are the
detector's positive side (now the setup for the limit, not the headline);
Section 5 is the defense the limit motivates.*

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

**Scope note**: the capability described immediately below is Framing B's
(the training-time backdoor's) threat model specifically -- it does NOT
describe Phase A (the headline). Phase A's forgery needs no training-
pipeline access at all: its mechanism is the non-identifiability of an
unobserved diffusivity field under an exact (fully known) governing
operator -- an attacker who can only report a self-consistent `(V, D)`
pair (e.g. at the point of output, not training) is already sufficient.
Do not let this section's language imply the paper's overall/headline
threat model requires gray-box pipeline access; that requirement is
scoped to Framing B alone.

**Attacker capability (Framing B, folded-in sub-threat)**: white-box or
gray-box access to the training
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

**Novelty re-check on the Phase A framing (2026-07-18, second pass).**
Searched the *framed* claim now that Phase A leads: "PINN residual null-space
adversarial forgery / inverse-problem non-uniqueness" and "cardiac digital
twin adversarial attack / diffusivity gauge freedom." Result: the framing is
clear. (a) PINN inverse-problem ill-posedness and non-uniqueness are
well-studied, but as a *numerical reliability* concern (stability under noise,
uncertainty calibration -- e.g. naPINN, residual-calibrated uncertainty), not
as an *adversarial* null space an attacker exploits to forge a diagnosis while
passing a physics-consistency check. (b) Cardiac digital twins are a busy area
(UK-Biobank-scale CDT populations; CV/diffusivity estimation from ECG) with no
adversarial/security angle found. Two adjacent papers are worth citing *for*
this work rather than against it: **data-driven cardiac diffusivity estimation
from 12-lead ECG** (makes the Section-5 defense -- an independent `D`
observation -- concretely practical, not hypothetical), and **identifiability
of the ventricular conduction system from surface ECG** (arXiv:2411.00165 --
the closest identifiability-adjacent work; position Phase A as "twin
non-identifiability, weaponized as an undetectable forgery, with the defense
that identifiability analysis implies"). No paper combines adversarial forgery
+ physics-residual detector blind spot + forward-problem gauge freedom + cardiac
EP. Novelty claim stands; refresh once more the week of submission.

**Novelty re-check, third pass (2026-08-16, Step 4 of the Phase A6 closure
work).** Four targeted axes, re-checked for anything new since 2026-07-18:

(a) *Closest neural-operator-digital-twin-security paper*: "Adversarial
Vulnerabilities in Neural Operator Digital Twins: Gradient-Free Attacks on
Nuclear Thermal-Hydraulic Surrogates" (arXiv:2603.22525, Mar 2026). Its
threat model is a classical adversarial-EXAMPLE attack -- a sparse,
physically-plausible sensor-input perturbation exploiting a sensitivity
mismatch between the neural operator's learned latent distance and the
true physics-relevant distance. No gauge-field co-adjustment, no
governing-equation-residual detector, no cardiac EP, no forgery-of-a-
diagnosis framing. Cite as the nearest adjacent digital-twin-security
paper, explicitly distinguished by mechanism and domain.

(b) *Identifiability/gauge-freedom line*: real, if distant, company has
appeared. "On the (Non-)Identifiability of Steering Vectors in Large
Language Models" (arXiv:2602.06801) shows LLM steering directions are
non-identifiable up to a large equivalence class from parameterization
symmetries -- an infinite Cramer-Rao bound on null-space components --
the SAME abstract mechanism (gauge freedom -> null space -> exploitable
ambiguity) this paper's Phase A formalizes, in a completely unrelated
domain (LLM interpretability, not PDEs). "GaugeFixer" (bioRxiv, genomics
sequence-function models) is a gauge-fixing DEFENSE against
non-identifiability in yet another domain, structurally parallel to
Section 5's defense. Neither touches adversarial forgery or cardiac/PDE
structure. Cite both as evidence the underlying pattern -- gauge freedom
as an exploitable-and-defensible null space -- is being independently
recognized across ML in 2026: this SUPPORTS the novelty claim (a
recognized general pattern, brought for the first time to a domain --
cardiac PDE twins -- where it has not yet been identified), not just a
one-off construction.

(c) *New PDE structural-identifiability theory*: arXiv:2606.30289 extends
structural functional identifiability to PDEs/SDEs (function/parameter
entanglement); a separate result establishes structural identifiability
for linear-in-parameter parabolic PDEs via auxiliary elliptic operators
(monodomain is itself parabolic reaction-diffusion). Both purely
forward/mathematical, no adversarial framing, no cardiac application --
useful supporting citations that diffusivity-gauge freedom in
parabolic PDEs is a real, actively-theorized phenomenon, not special
pleading unique to this paper's construction.

(d) *Cardiac-twin security since 2026-07-18*: no new hit. The adjacent
power-systems-PINN-security line has grown more concrete, though --
"Learning Without Adversarial Training...FDIA" (arXiv:2604.22784) and
"GenAI-FDIA" (arXiv:2605.18873) are now specific, real 2026 papers
combining PINNs with attack-detection framing in a different
critical-infrastructure domain (power grids) -- a stronger adjacent-domain
precedent than the single vague hit the 2026-07-18 pass had. Still
non-overlapping: no gauge-freedom/forgery angle, no cardiac EP.

*Bonus, not previously flagged*: the ABSTRACT pattern Phase A formalizes --
a detector has a null space, and a sufficiently well-constructed forgery
hides inside it -- is being independently rediscovered in adjacent security
domains in 2026 (null-space image/video watermarking and deepfake-detection
blind-spot papers, e.g. arXiv:2512.22501, arXiv:2601.21408). Favorable
context, not a threat: it signals a recognized, general security-relevant
phenomenon rather than an idiosyncratic one, while none of these instances
touch governing-equation residuals, gauge fields, or cardiac twins.

**Updated positioning sentence (fourth pass, post provenance-audit --
`docs/PROVENANCE_AUDIT_REALDATA.md`)**: "We formalize physics-legal
forgery of a cardiac digital twin as a null-space construction on the
monodomain residual operator, prove the forgery set is nonempty, and
demonstrate it on synthetic tissue, seed- and geometry-swept for
robustness, against the same residual detector that catches naive
tampering; a companion construction evaluated on a real acquisition's
grid geometry (synthetic substance throughout) is reported honestly as a
limitation, not a real-tissue validation. The underlying
pattern -- gauge freedom producing an exploitable, and defensible, null
space -- is independently emerging across machine learning in 2026 (LLM
steering-vector non-identifiability, genomic gauge-fixing); this paper is
the first to bring it, with a constructive proof and a concrete defense,
to a physics-constrained, clinically-relevant PDE domain."

**Positioning sentence (fifth pass, post metric-reconciliation -- see
`docs/RESULTS_NARRATIVE_EVIDENCE_FIRST.md`'s framing note, load-bearing
for the abstract)**: the fourth pass above still stands, sharpened by one
clause the abstract and intro must carry forward verbatim in spirit: "the
gauge-freedom forgery is provably invisible in the idealized synthetic
construction (a 20.7x residual-magnitude drop under co-adjustment) and
that invisibility is fragile -- it degrades to no measurable effect (1.0x)
once the construction departs from that idealization (a real acquisition's
grid geometry, synthetic substance throughout)." Frame as a *mapped
boundary* of where the limit result's guarantee holds, not as a synthetic
success and a real-data failure -- the theorem itself (Sec. 4a's
degeneracy argument) is what predicts a boundary must exist; finding it
is completing the result, not undercutting it.

**Confirmed novelty rating: 5.5-6/10.** Strong on the specific-combination
claim -- (a), (c), (d) leave the cardiac-EP + adversarial-forgery +
physics-residual-detector + gauge-freedom combination unclaimed by anyone
else, and (b)'s cross-domain parallels only reinforce that the pattern
is real and generalizable, not a novelty risk. Not higher than 6/10
because each constituent piece (gauge-freedom non-identifiability,
null-space-blind detectors as a general concept, PINN-based
physics-consistency security) is independently well-established elsewhere
as of 2026 -- the honest framing is a novel, rigorous SYNTHESIS +
constructive proof + concrete demonstration in a new domain, not a wholly
new phenomenon. Refresh again the week of submission.

## 3a. Related Work -- draft prose (four contrasts, tight and hedged)

Submission-ready paragraphs, one per contrast axis established in the
novelty re-checks above. Each is deliberately hedged to the strength the
literature search actually supports -- no contrast claims more distance
from prior work than the search verified.

**Distinct from the nearest neural-operator-digital-twin attack.**
The closest prior work on digital-twin security, "Adversarial
Vulnerabilities in Neural Operator Digital Twins: Gradient-Free Attacks
on Nuclear Thermal-Hydraulic Surrogates" (arXiv:2603.22525), targets a
different mechanism in a different domain: a classical adversarial-
example attack exploiting a sensitivity mismatch between a neural
operator's learned latent distance and the true physics-relevant
distance, evaluated on nuclear thermal-hydraulic surrogates. It does not
involve a gauge field, a governing-equation-residual detector, or a
forged diagnosis -- its attacker perturbs sensor inputs; ours co-adjusts
an unobserved material parameter to satisfy the governing equation
exactly. We are aware of no prior work combining a physics-residual
detector with an adversary who can also claim the physics.

**Validated by the gauge-freedom/identifiability line, not undercut by
it.** Two 2026 results establish that gauge freedom producing an
exploitable, or defensible, null space is a real, recognized pattern
outside physics-informed modeling entirely: non-identifiability of
steering vectors in large language models, where parameterization
symmetries admit a large equivalence class of behaviorally-indistinguishable
interventions (an infinite Cramer-Rao bound on the null-space component);
and "GaugeFixer," a gauge-fixing defense against parameter
non-identifiability in genomic sequence-function models. Neither touches
adversarial forgery, PDE structure, or cardiac physiology -- we cite them
as evidence that the mechanism we formalize is a general phenomenon
independently emerging across machine learning, not an artifact specific
to this construction, which strengthens rather than weakens the novelty
of bringing it, with a constructive proof, to a physics-constrained
clinical domain.

**Grounded by, not preempted by, new PDE structural-identifiability
theory.** Concurrent theoretical work extends structural functional
identifiability analysis to PDEs and SDEs, and a separate result
establishes structural identifiability for linear-in-parameter parabolic
PDEs via auxiliary elliptic operators -- the monodomain equation is
itself parabolic reaction-diffusion. Both are purely forward and
mathematical, with no adversarial framing and no cardiac application;
they support our central premise (diffusivity-gauge freedom is a real,
actively-theorized property of this PDE class) without anticipating our
contribution (that this same freedom is a weaponizable, and defensible,
detector blind spot).

**First to combine this mechanism with cardiac electrophysiology, against
the class of detectors it defeats.** The cardiac-EP-PINN literature (EP-PINNs,
arXiv:2112.07703; anti-arrhythmic drug characterization, arXiv:2403.08439;
PINO for cardiac EP, arXiv:2511.08418) is entirely about forward/inverse
modeling accuracy, with no security or adversarial framing; no new entry
appeared in this area as of this session's most recent search pass. The
detector class we show has a provable, structural blind spot --
**physics-residual consistency detectors**: any detector that flags
tampering by a mismatch between a model's output and its own governing
equation, of which D1 and D4 in this framework are concrete instances.
This detector class is itself an emerging pattern in adjacent
critical-infrastructure domains, most concretely in power-systems state
estimation (arXiv:2604.22784, arXiv:2605.18873), which combine PINNs
with attack-detection framing without a gauge-freedom angle. (Note:
"SPECTRA" was checked against the literature and is not a name for this
detector class -- the one real paper by that title, arXiv:2603.26482, is
an unrelated spectral-feature activity-recognition architecture; no
citation to it belongs here.) To our knowledge, this is the first work
to identify a structural null space in a physics-residual consistency
detector -- in any domain -- and the first adversarial or security
framing of cardiac-EP-PINNs specifically.

## Which framing leads -- SUPERSEDED by Phase A (2026-07-18)

> **Update.** The decision below (Framing A: residual detection, leads;
> Framing B: training-time backdoor, folds in) still holds *as a
> sub-structure*, but it is no longer the headline. Phase A subsumes both:
> the detector's success (Framing A) and the backdoor's residual-invisibility
> (Framing B's 0.448) are now the two sides of the null-space limit result in
> Section 0. Concretely, the reframing:
>   - Framing A (naive-tamper detection, real-data 0.926) becomes the
>     *positive control* in Section 0's contrast -- "the detector works, here
>     is exactly when."
>   - Framing B's 0.448 non-localization and its stealth/detectability
>     coupling become *early evidence of the null space* (NULLSPACE_THEORY
>     Section 7): a data-fidelity backdoor drifts toward the residual kernel,
>     so it half-vanishes; a deliberate gauge co-adjustment (Phase A) fully
>     vanishes. Same phenomenon, accidental vs constructed.
>   - The paper's spine is now: setup (Sec 1-2) -> the detector works on naive
>     tampering (Sec 1-2 evidence + A's naive control) -> **the limit** (Sec 0
>     / Phase A) -> **the defense** (Sec 5) -> honest scope.
>
> The original resolution is retained below for the record.
>
> **Second update, provenance audit (`docs/PROVENANCE_AUDIT_REALDATA.md`,
> this session)**: every "real-data 0.926" / "validated on real tissue" /
> "real optical-mapping tissue" phrase in the historical text below (and
> anywhere else in this document) describes a construction whose ONLY
> real quantity is a recording's pixel-grid SHAPE -- the twin, the field,
> the injected lesion, and the ground truth are all synthetic (the model
> trains purely on `data/generated`). Read every occurrence below as "a
> synthetic construction evaluated on a real acquisition's grid geometry,"
> not a real-tissue validation. The historical prose is left unedited
> below for the record; this note is the correction, and the operative,
> current framing is Section 0 -- 3's "fourth pass" positioning sentence
> (synthetic tissue leads, real-geometry leg reported as a limitation).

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

**Positioning sentence (revised for the Phase A headline)**: "We formalize
physics-legal forgery of a cardiac digital twin as a null-space construction
on the monodomain residual operator, prove the forgery set is nonempty (any
diagnosis-changing state fake can be made residual-invisible by co-adjusting
the unobserved diffusivity), demonstrate it explicitly on synthetic and real
optical-mapping tissue against the same residual detector that catches naive
tampering, and give the defense the limit implies: break the null space with
an observation the forgery cannot simultaneously satisfy."

## 5. Defense -- break the null space (Phase A5)

The limit is not nihilistic; it is prescriptive. The blind spot is exactly
`ker(L)`, and that kernel is large because the diffusivity `D` is unobserved
(the gauge-sensitivity `L_th` is what cancels the state-fake's residual). So
the defense is not a better residual threshold -- thresholding a quantity that
is identically zero on the forgery cannot help -- but an **independent
constraint `C[u; theta]` that does not share `L`'s kernel**, with detection on
the joint `(R, C)`. The forgery then survives only in
`ker(L) ∩ ker(D C)`, a strictly smaller set.

**Decided (locked): Path A -- the sparse ground-truth-`D` anchor is THIS
paper's defense.** Not multi-physics cross-consistency, not the global
conservation invariant -- those remain noted as alternatives (below) but are
not developed further here. The defense **stays theoretical**: named as
future work, with a concrete protocol (not just a gesture at one), and cited
against real precedent for this defense *class* (gauge-fixing against
non-identifiability). This is a scope decision, not a placeholder -- do not
drift into building the multi-physics variant, or an empirical build-out of
Path A itself, without a separate, explicit re-scoping decision (this
project's standing rule on scope changes).

**The Path A protocol** (full derivation: `docs/NULLSPACE_THEORY.md` Section
8's transport-equation argument -- pinning `xi` on a support generically
over-determines (PDE-xi)):
  1. Fix `K` sparse ground-truth conductivity measurements (biopsy, an
     independent imaging modality, or reference electrodes with known local
     conductivity) at points `{x_k}`, chosen to include at least one point
     inside any region a clinical readout could flag.
  2. Detect on the joint statistic: the existing residual `R` (unchanged),
     AND `C = max_k |D_claimed(x_k) - D_measured(x_k)|` against the anchors'
     own measurement uncertainty.
  3. Flag as forged if `R` exceeds its clean-null threshold OR `C` exceeds
     the anchors' measurement tolerance -- the forger must now solve
     (PDE-xi) subject to `xi(x_k)` fixed at each anchor, which (Section 8)
     generically has no solution for an arbitrary diagnosis-changing `eta`
     once anchors constrain the transport characteristics.
  4. **Precedent for this defense class**: "GaugeFixer" (bioRxiv, genomics
     sequence-function models) resolves parameter non-identifiability by
     fixing the gauge directly -- pinning enough of the ambiguous parameter
     space with independent constraints to collapse the equivalence class --
     the same move as Path A, in an unrelated domain. Cited as evidence this
     defense pattern (anchor/fix the gauge rather than re-threshold the same
     residual) is an established, working approach elsewhere, not a novel
     risk unique to this proposal.

Not pursued further in this paper (alternatives, noted for completeness,
full argument in `docs/NULLSPACE_THEORY.md` Section 8):
  - **Multi-physics cross-consistency** (an electromechanical measurement
    constraining `V` through an operator that doesn't share `D`'s kernel) --
    the more expensive, more general alternative; a full electromechanical
    build-out is out of scope for this paper specifically, not just
    "future work" in general.
  - **A global conservation invariant** (activation-timing / flux balance)
    that a local `xi` cannot fake -- weaker but cheap; not developed here.

The closing move: a single-physics residual detector should ship with an
explicit statement of its kernel and at least one kernel-breaking observation
(Path A, here), because a gauge-consistent forgery passes by construction
otherwise.
