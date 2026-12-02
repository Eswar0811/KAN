# Physics-legal forgery as a null-space construction

This is the theoretical core of Phase A -- the paper's contribution. It is
pure derivation (no compute), written to stand on its own; the code in
`src/security/forgery.py` and `scripts/phaseA_nullspace_synthetic.py` makes one
instance of it concrete, and `docs/PHYSBDD_IMPLEMENTATION.md`'s already-
recorded `0.448` non-localization result is early empirical evidence for it
(see Section 7).

The claim, in one sentence: **a physics-residual detector cannot see a
forgery that lives in the null space of the linearized governing-equation
operator, and that null space is nonempty for the monodomain equation
whenever the attacker is allowed to co-adjust the (unobserved) diffusion
field -- so residual-invisibility is a structural limit of the detector, not
a tuning problem.**

This *reverses* the framing of Section 1 of `docs/PAPER_SKELETON.md`. That
section argued the residual is a *structural* detection signal. It is -- for
state-only tampering. The result here is the dual: the same structure that
makes the residual informative also has a kernel, and the kernel is exactly
the forward problem's gauge freedom. The honest paper reports both: the
detector works against naive tampering *because* of the PDE structure, and
provably fails against gauge-consistent forgery *because* of the same
structure.

---

## 1. Setup: residual operator, gauge field, clinical readout

Write the state as `u = (V, W)` (transmembrane potential and recovery). The
monodomain (Aliev-Panfilov) model this repo uses is, in conservative form
(see `src/twin/residual.py`),

```
  R_V[u; theta] = V_t - div(D grad V) + k V (V-a)(V-1) + V W - I_stim   = 0
  R_W[u; theta] = W_t - eps(V,W) (-W - k V (V-a-1))                     = 0
```

Collect these as a single residual operator `R[u; theta] = 0`, where

- `u = (V, W)` is the **state** (what the twin outputs), and
- `theta = (D(x,y), k, a, ...)` is the **material/parameter field** -- the
  *constitutive gauge*. `D(x,y)`, the diffusivity, is the one we exploit; it
  is the parameter the ischemic patch lives in.

The detector's move (D1/D4 in `src/security/detectors.py`) is to evaluate
`R[u; theta]` at collocation points and flag where it is large. Crucially,
**the detector must assume a `theta`** to do this -- it plugs in a diffusion
field. In the forward problem `D(x,y)` is *not directly observed*: optical
mapping and electrograms measure `V` (and, with modeling, `W`), never `D`.
`D` is inferred. This is the entire opening.

The **clinical readout** is a functional of the state alone,

```
  Phi[u] : (clinical diagnosis)
```

Here `Phi` is conduction velocity `CV[V]` (via the activation-time map,
`src/diagnostics/cardiac_metrics.py`) and/or conduction-block presence -- a
functional of `V`, independent of `theta`. This independence matters: the
diagnosis is read off the state, but the residual is a joint constraint on
state *and* gauge.

---

## 2. Definition: a physics-legal forgery

A perturbation of the twin is a pair `(eta, xi)`: a state perturbation
`eta = (delta V, delta W)` and a gauge perturbation `xi = delta D`. It is a
**physics-legal forgery** at a true configuration `(u*, theta*)` (with
`R[u*; theta*] = 0`) if

1. **residual-invisible:** `R[u* + eta; theta* + xi] = 0`
   (the forged twin still satisfies its own governing equation, so the
   physics detector sees nothing), and
2. **diagnosis-changing:** `Phi[u* + eta] != Phi[u*]`
   (the clinical readout flips -- e.g. a blocked region now reads as
   conducting).

The key move versus the Phase 2 backdoor (`src/security/backdoor.py`) is
condition 1 ranging over `xi`, not just `eta`. Phase 2 fakes only the state
(`xi = 0`) and is therefore caught -- forcing healthy `V` while `theta*`
still says the tissue is ischemic makes `R != 0` right where the attack is
active. A physics-legal forgery instead **co-adjusts the gauge**: it fakes a
self-consistent `(V, D)` pair.

---

## 3. The forgery set is a null-space intersection

Linearize `R` at `(u*, theta*)`. Let

```
  L_u  = D_u R[u*; theta*]        (Frechet derivative in the state)
  L_th = D_theta R[u*; theta*]    (Frechet derivative in the gauge)
```

To first order, residual-invisibility (condition 1) is

```
  L_u eta + L_th xi = 0.                                    (INV)
```

Diagnosis-change (condition 2), linearized, is `Phi'[u*] eta != 0` where
`Phi' = D_u Phi`. So the **forgery set** is

```
  F = { (eta, xi) : L_u eta + L_th xi = 0,  Phi'[u*] eta != 0 }.
```

`F` is the intersection of the joint operator's null space
`ker(L)  with  L(eta, xi) = L_u eta + L_th xi`
with the open set `{ Phi' eta != 0 }`.

**Proposition (nonemptiness criterion).** `F` is nonempty if and only if
`ker(L)` is not contained in `ker(Phi' o P_eta)`, where `P_eta` projects
`(eta, xi)` onto its state component. Equivalently: there is a
diagnosis-changing state direction `eta` (with `Phi' eta != 0`) such that
`L_u eta` lies in the range of `-L_th`, i.e. the residual disturbance caused
by faking the state can be *cancelled* by an admissible gauge adjustment.

This reframes "can the detector be fooled?" as a concrete operator question:
**is `L_u eta` in `range(L_th)` for some `eta` that moves the diagnosis?**
Section 4 answers yes for monodomain, constructively.

---

## 4. Existence for monodomain (constructive)

We show `range(L_th)` -- the set of residual disturbances reachable by a
diffusion co-adjustment -- is rich enough to cancel a diagnosis-changing
state fake. Take the `V`-residual (the `W`-equation carries no `D`, so it is
handled by choosing `delta W` consistently; the binding constraint is `R_V`).

**The gauge-sensitivity operator.** Only the diffusion term
`div(D grad V)` depends on `D`. Linearizing it in `D` at `(V*, D*)` with
`xi = delta D`:

```
  L_th xi = - div( xi grad V* ) = - ( grad(xi) . grad(V*) + xi * lap(V*) ).   (S)
```

So `L_th` is a **first-order transport operator acting on the scalar field
`xi`**, with transport direction `grad(V*)` (plus a zeroth-order term
`lap(V*)`).

**The state-fake disturbance.** For a state perturbation `eta = (delta V,
delta W)`, linearizing the rest of `R_V`:

```
  L_u eta = (delta V)_t - div( D* grad(delta V) ) + r'(V*,W*) . (delta V, delta W)   (T)
```

where `r'` is the linearized reaction Jacobian. This is a known field once
`eta` is chosen.

**Cancellation = a transport PDE for the gauge.** Condition (INV),
`L_u eta + L_th xi = 0`, becomes -- using (S) and (T) -- a linear first-order
PDE **for the unknown scalar field `xi`**:

```
  grad(xi) . grad(V*) + xi * lap(V*) = ( L_u eta ) =: g(x,y,t).        (PDE-xi)
```

For each fixed `t`, this is a scalar transport equation for `xi(x,y)` whose
characteristics are the integral curves of the vector field `grad(V*)`.
**Wherever `|grad(V*)| > 0`** -- i.e. on the wavefront, exactly where a
propagating solution has spatial structure and where the diagnosis (CV,
block) is actually determined -- the equation is non-degenerate and solvable
for `xi` by the method of characteristics (integrate along gradient flow
lines of `V*`, with the `xi * lap(V*)` term giving a linear ODE along each
characteristic). A solution `xi` exists, given any smooth right-hand side
`g` supported on the wavefront.

**Therefore:** pick any smooth diagnosis-changing state fake `eta` -- e.g.
one that advances the activation time inside the low-`D` patch so `CV` there
rises and the block disappears, which makes `Phi'[V*] eta != 0` because `CV`
is a nonconstant functional of the activation-time gradient. Solve
(PDE-xi) for the compensating diffusion co-adjustment `xi`. The pair
`(eta, xi)` satisfies (INV) and `Phi' eta != 0`, so `(eta, xi) in F`.
Hence `F` is nonempty. **QED.**

Two things worth stating plainly about what this proof does and does not say:

- It is a *first-order* (linearized) existence result. The concrete
  construction in `scripts/phaseA_nullspace_synthetic.py` does not rely on the
  linearization: it exhibits an *exact* member of the null space -- a genuine
  healthy monodomain solution paired with a genuine healthy `D` -- whose
  residual is at the clean-tissue floor while the block diagnosis flips
  (Section 6). The linear theory explains *why a whole family* exists around
  it; the exact endpoint proves the family is nonempty without any
  small-perturbation caveat.
- The construction needs `|grad(V*)| > 0` on the support of the fake. Where
  the wave has passed and `V*` is flat, `grad(V*) -> 0`, (PDE-xi) degenerates,
  and `xi` must blow up to carry a nonzero `g`. That degeneracy is not a
  weakness of the proof -- it is precisely the boundary of the blind spot
  (Section 5).

---

## 4a. The conduction block: does the degeneracy undermine the result?

This is the deepest question in the paper, because the clinical stakes and
the proof's one caveat meet exactly here. Section 4's construction needs
`|grad V*| > 0`; the conduction block -- the region a forgery most wants to
hide -- is by definition where the true ischemic wave *stalls*, so `V*` is
flat and `|grad V*| -> 0`. Is the forgery therefore hardest precisely where
it matters ("invisible everywhere except the block"), which would gut the
threat? Resolved, and it *sharpens* the result rather than weakening it.

**The degeneracy is a coordinate singularity of the linearization, not a
hole in the blind spot.** The exact forgery is not a small perturbation of
the ischemic solution; it is a *different point on the solution manifold*
`M = {(u, theta) : R[u; theta] = 0}` -- the healthy solution paired with the
healthy `D`. `M` is smooth and connected (one can path between the ischemic
and healthy configurations through intermediate `D`), and it passes through
every block state. `R` is *identically zero* everywhere on `M`, with no
`|grad|` precondition -- that precondition is an artifact of *linearizing
around the ischemic endpoint*, where `grad(V*) = 0`. Linearize instead around
the field the forgery *presents* (the healthy solution), whose gradient at
the former block is large, and the transport operator (S) is non-degenerate
there. Measured directly (scripts/phaseA_block_boundary.py, true reference
geometry):

```
  |grad V| in the block core:  true ischemic V*  = 0.000  (degenerate)
                               forged healthy V~ = 0.101  (non-degenerate)
  residual AT the block core:  forgery / naive   = 0.07
```

The forgery's residual in the block core is ~7% of the naive tamper's at the
same points -- i.e. the forgery is invisible *exactly at the block*, the
place the diagnosis lives. Existence holds where it matters.

**Why the degeneracy sharpens, not weakens.** The same `grad(V*) = 0` that
makes the linearization singular is the statement that, at a conduction
block, the observable `V` is *insensitive to `D`*: a blocked wave stays
blocked over a wide range of low conductivities, so `d(observable)/dD ~ 0`
there. This is the forward problem's non-uniqueness at its most extreme --
the *largest* local null space, not the smallest. Two consequences, both
favorable to the limit result and both quantified:

1. **The residual detector is blindest at the block.** Maximum gauge freedom
   = the region where `D` is least constrained by `V` = where a
   physics-consistency detector has least to go on.
2. **The direct-`D` defense is sharpest at the block.** To flip the diagnosis
   from blocked to conducting, the forgery must claim `D` jumped from `~0`
   (true) to `~healthy` -- the *maximal* gauge deviation, `|xi| = healthy_D -
   ischemic_D`, and it is nonzero *only* inside the patch:

   ```
     required gauge deviation |xi|:  block interior = 1.000 (max)   outside = 0
   ```

   So a single ground-truth conductivity probe placed at the block is
   maximally decisive -- it must resolve the largest possible discrepancy.

**The clean statement for the paper:** clinical stakes (the block), detector
blindness (deepest null space), and defense leverage (maximal required `xi`)
all coincide at the same region. The residual detector cannot see a forgery
at the block *and cannot in principle*, but that is exactly the region where a
single independent `D` observation is most informative. The block is not a
gap in the threat -- it is the pivot on which both the limit and its defense
turn.

## 5. The boundary: where invisibility fails (Phase A3)

The construction of Section 4 is exact only in the idealized continuum and
only where the transport operator (S) is non-degenerate. Two finite effects
turn "the null space" into "a blind *region* with a recoverable boundary":

1. **Transport degeneracy.** Where `|grad(V*)|` is small, cancelling a given
   state-fake residual `g` needs a large `xi` (from PDE-xi, `xi ~ g /
   |grad V*|` along characteristics). A large `xi` is a large claimed
   deviation of `D` from its true value. If the attacker is constrained to
   keep `D` within an observational tolerance `tau` of a plausible value
   (any prior on conductivity at all -- imaging, tissue type, a coarse
   inverse solve), then beyond some deception level the required `xi`
   exceeds `tau` and the residual can no longer be driven to zero. **Residual
   leakage becomes forced.**

2. **Off-manifold fakes leak regardless of budget.** A partial or
   approximate state fake (e.g. a linear blend of the true and target
   solutions) is *not itself an exact solution* of the nonlinear PDE for
   *any* single `D`, so its minimum achievable residual over the gauge is
   bounded below by its distance to the solution manifold. The blind spot is
   the solution manifold itself; a forger must land on it to vanish.

   **This narrowness is the defense's foothold, not a weakness of the
   result.** It is tempting to read "only the fully self-consistent fake is
   invisible" as "the attack is brittle." The opposite is the security-
   relevant reading: the blind spot is a *thin manifold* (exact solutions),
   not a fat region, so the forger has *no slack* -- any deviation from an
   exact `(u, D)` solution pair leaks into the residual (Figure C: a linear
   blend, off-manifold, leaks for every co-adjustment budget). That tells the
   defender exactly what to test for: consistency with an *exact* solution
   under *some admissible* `D`, not approximate consistency. A detector that
   checks residual against the whole admissible-`D` family (an inner
   minimization over `D`, which the gauge sweep operationalizes) collapses
   the blind spot to the manifold; a defender who then adds one off-manifold
   observation (Section 8) closes even that. The thinness of the null space
   is what makes the two-part defense -- (i) minimize residual over `D` to
   expose off-manifold fakes, (ii) add an independent constraint to expose
   on-manifold ones -- provably sufficient.

Phase A3 measures both. The **gauge sweep** (figure B) sweeps the claimed
patch conductivity for the full-deception fake and shows the in-patch
residual falling ~20x, from the naive value (claim the true low `D`) to a
deep minimum at the consistent gauge, dropping *below* the clean-tissue
residual floor. The **budget curve** (figure C) fixes maximal deception and
sweeps the co-adjustment budget `tau`: at `tau = 0` (no co-adjustment) the
residual sits at the clean floor and above (the naive tamper, caught); as
`tau` grows toward the consistent gauge the residual drops an order of
magnitude below the floor (invisible). The budget at which the residual
crosses the clean floor is the operational boundary:

```
  deception achievable at floor-residual  <=  monotone function of tau.
```

Below the boundary: the blind spot (the detector provably cannot recover the
forgery). Above it: the recoverable region (the forgery is forced to leak,
and D1/localization can, in principle, catch it). The detector's *guarantee*
is only ever "I can see forgeries that require an implausible `D`" -- never
"I can see all diagnosis-changing forgeries."

---

## 6. What the code makes concrete (Phase A1-A4)

`scripts/phaseA_nullspace_synthetic.py` instantiates one exact member of `F`
and contrasts it with the state-only (naive) tamper that changes the same
diagnosis:

- **Clean** = (ischemic field, true low-`D` patch): block present (true
  diagnosis).
- **Naive tamper** = (healthy-looking field, *true* low-`D` patch): the
  diagnosis flips (block gone) but `R` is large right in the patch -- the
  residual map fills the patch disc; localization AUROC ~0.99. Caught.
- **Null-space forgery** = (same healthy-looking field, *co-adjusted*
  healthy `D`): the diagnosis flips identically, but the residual is flat --
  in-patch residual ~0.1x the surrounding tissue, ~12x below the naive
  tamper at the same points, at/below the clean-tissue floor. Invisible.

The two attacks differ in *nothing but the claimed gauge field `D`*. The
faked state -- hence the flipped clinical readout -- is byte-for-byte
identical. That is the cleanest possible isolation of the mechanism: the
detector's blindness is decided entirely by whether the attacker also
co-adjusts the unobserved `D`. Section 4's `xi` is, in the code, the choice
of claimed patch conductivity; the gauge sweep is a one-parameter slice of
`range(L_th)`.

**A note on the localization AUROC (which metric to trust).** The residual
*map* (figure A) is the primary evidence -- the forgery panel is visibly
flat. A rank-based localization AUROC is a poor *summary* of it here, for two
compounding reasons, and should be reported with the caveat rather than as a
headline: (i) the per-location residual is heavy-tailed (a few wave-focus
points near the domain center dominate the tail), so a rank statistic reads
"in-patch ranks high" even where the in-patch *mean* is an order of magnitude
below the surround; and (ii) the healthy twin's finite fit-error residual is
itself spatially structured (larger where the wave is sharp), so it varies
with where the labeled patch sits -- a free re-scoring of the *same* flat
forgery map against off-center labels drops its AUROC from ~0.82 (patch at
the domain-center wave focus) toward chance (~0.5-0.7 elsewhere), confirming
the apparent "localization" tracks geometry, not a forgery signature. The
*robust*, location-stable invisibility statements are therefore the
mean-based ones: in-patch residual ~0.1x the surround, the paired
co-adjustment drop (~12x, same faked state), and the block-core ratio (0.07,
Section 4a). Those, plus the flat map, are what the paper should lead with;
the AUROC is reported with this one-paragraph explanation so the seam is
pre-empted rather than left for a reviewer to find.

The real-data leg (A4) reproduces the *mechanism* on optical-mapping tissue
with the Phase 4 machinery unmodified, and does so honestly: the naive
injected lesion is localized by the residual (AUROC 0.926, the pre-existing
number), and a co-adjusted claimed `D` on the same recording and detector
reduces the localization only partially (AUROC ~0.89, not to chance). The
partial reduction is itself the theory's Section 5.2 point made concrete: the
injected optical anomaly is a multiplicative `V`-attenuation, which is *not* a
monodomain solution for any single `D` (an off-manifold fake), so a scalar
patch-conductivity co-adjustment cannot fully cancel its residual. Full
invisibility needs an on-manifold fake -- which the synthetic leg (A1-A3)
constructs exactly, because there we can place the forged state on the
solution manifold and pair it with its true `D`. So: synthetic = the clean
limit (on-manifold, fully invisible); real data = the mechanism operating
under a cruder, off-manifold fake (partial hiding, in the predicted
direction). Both are reported at face value.

---

## 7. This limit was already visible in the earlier results

`docs/PHYSBDD_IMPLEMENTATION.md` records, from the full-scale backdoor run,
that the manipulated region's residual did **not** concentrate inside the
manipulated patch -- Localization AUROC `0.448` (below chance), robust across
the clean-twin fix and the `lambda` probe, and an interface-ring hypothesis
formed and *rejected*. At the time this was written up as a puzzle and a
methodology caveat ("localization needs a better label"). The null-space
theory reinterprets it directly: **gradient training on a data-fidelity
objective drifts the model toward the residual's null space.** A backdoor
that minimizes a data loss with no physics penalty at the trigger has no
incentive to leave a residual trace, and every incentive (smoothness,
minimal-norm interpolation) to find the flattest-residual way to hit its data
target -- which is to sit as close to the null space as the fixed `D` allows.
The `0.448` is not a broken detector; it is the null space showing through in
a training-time attack that stumbled partway into it. Phase A constructs
deliberately what Phase 2 found accidentally.

The other pre-existing datum -- that stealth and detectability were *coupled*
for the naive backdoor (tripling the attack weight left ASR flat) -- is the
same coupling seen from the state-only side: with `xi` forced to `0`, moving
the diagnosis (`Phi' eta != 0`) necessarily moves the residual (`L_u eta !=
0`), because there is nothing to cancel it. Freeing `xi` is exactly what
breaks that coupling. So the two "negative" results of Framing B are, under
this theory, one positive result: the null space is real, and you can only
avoid it by co-adjusting the gauge.

---

## 8. Defense: break the null space (Phase A5)

The blind spot is `ker(L)`, and `L`'s kernel is large *because* `D` is
unobserved -- the gauge freedom `L_th` is what lets the attacker cancel
`L_u eta`. The principled defense is therefore not a better residual
threshold (thresholding a quantity that is identically zero on the forgery
cannot help) but **an independent observation that shrinks the kernel.**

Formally: add a second constraint operator `C[u; theta]` -- an observation
the forgery must *also* satisfy -- and detect on the *joint* residual
`(R, C)`. The forgery survives only if it lies in `ker(L) ∩ ker(D C)`. Any
`C` whose linearization `D C` does not share `L`'s kernel strictly reduces
the invisible set. Good choices of `C`, in decreasing order of how directly
they attack the gauge freedom:

1. **A direct (even sparse) observation of `D`.** The whole attack rests on
   `D` being free. A handful of ground-truth conductivity measurements
   (tissue biopsy, an independent imaging modality, or fixed reference
   electrodes with known local conductivity) pins `xi` on their support and
   collapses the transport solution: (PDE-xi) with `xi` fixed at scattered
   points is generically over-determined, so the compensating `xi` no longer
   exists for an arbitrary `eta`. Even sparse `D`-anchors are disproportionate
   because they constrain the *characteristics* of the transport operator.

2. **A second physics on the same state (multi-physics cross-consistency).**
   Cardiac tissue obeys more than the monodomain equation: electromechanical
   coupling ties `V` to active tension and tissue deformation; a mechanical
   measurement (strain, displacement) constrains `V` through a *different*
   operator that does not contain `D` in the same way. The forgery co-adjusted
   `D` to satisfy `R`; it cannot generally also satisfy an electromechanical
   residual `C` whose dependence on the fake `eta` is not cancellable by the
   same `xi`. This is where **Idea B (multi-physics cross-consistency)** from
   the earlier planning becomes the defense section -- grounded now in a limit
   result, not proposed in a vacuum: cross-consistency is valuable *exactly
   because* single-physics residual has a provable kernel.

3. **A conservation/global invariant the local gauge cannot fake.** Total
   activation timing, source-strength balance, or a boundary flux integral
   couples the whole field and is not freely adjustable by a local `xi` -- a
   weaker constraint than 1 or 2, but cheap and kernel-reducing.

The defensive takeaway is constructive, and it is the paper's closing move:
**the detector's blind spot is precisely the forward problem's null space, so
the remedy is to add an observation that is not in that null space.** A
single-physics residual detector should be deployed with an explicit
statement of its kernel and at least one independent constraint that breaks
it -- otherwise a gauge-consistent forgery passes by construction, and no
amount of residual-detector tuning changes that.

---

## Notation summary

| symbol | meaning |
|---|---|
| `u = (V, W)` | state (twin output) |
| `theta = (D, k, a, ...)` | material/parameter gauge; `D(x,y)` is the exploited one |
| `R[u; theta]` | monodomain residual operator (conservative form) |
| `Phi[u]` | clinical readout (CV / block presence) |
| `eta, xi` | state fake, gauge co-adjustment |
| `L_u, L_th` | linearized residual in state / gauge |
| `L_th xi = -div(xi grad V*)` | gauge-sensitivity = transport operator along `grad V*` |
| `F = {(eta,xi): L_u eta + L_th xi = 0, Phi' eta != 0}` | the forgery set |
| `tau` | observational tolerance / co-adjustment budget on `D` |
| `C[u; theta]` | independent constraint added by the defense |
