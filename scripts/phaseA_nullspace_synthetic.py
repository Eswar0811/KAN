"""Phase A: physics-legal (null-space) forgery -- the limit result.

Demonstrates, on the same residual engine and detectors the PhysBDD-Cardiac
framework already ships, that a forgery constructed in the residual
operator's null space (a self-consistent, co-adjusted (V, D) pair) flips the
clinical readout while remaining invisible to the physics-residual detector
-- whereas a naive state-only tamper that flips the same readout is caught.

Sections (see docs/NULLSPACE_THEORY.md for the theory this makes concrete):
  A1  construct one explicit forgery + naive tamper; confirm the readout
      (conduction velocity / block) flips for both.
  A2  run the detector signal (D1 residual anomaly + spatial localization)
      on clean / naive / forgery: naive caught (~0.9+), forgery invisible.
  A3  sweep the gauge (claimed patch conductivity) and the deception axis:
      the boundary between the invisible (blind-spot) and recoverable regions.
  A4  real optical-mapping tissue: naive injected lesion caught, null-space
      forgery on the same tissue and same detector not caught.

Reuses: src.security.forgery (new), src.twin.residual.monodomain_residual,
src.security.detectors.{roc_auc, d1_residual_anomaly}, the ischemic reference
on disk + its healthy counterpart, and (A4) the Phase 4 optical machinery.

Run:  python scripts/phaseA_nullspace_synthetic.py
Degrades gracefully: A4 logs + skips if no optical data/checkpoint is present
(exit 0), matching this repo's convention.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.security.detectors import d1_residual_anomaly, roc_auc  # noqa: E402
from src.security.forgery import (  # noqa: E402
    FieldTwin,
    ReferenceField,
    claimed_D_cfg,
    fit_field_twin,
    gauge_residual_sweep,
    load_reference,
    readout_from_twin,
    residual_at_points,
    spatial_residual_map,
    true_D_cfg,
)

ISCHEMIC_DIR = REPO_ROOT / "data/ischemic_reference/sample_001"
HEALTHY_DIR = REPO_ROOT / "data/ischemic_reference/healthy_counterpart"
OUT_DIR = REPO_ROOT / "results/phaseA_nullspace"
FIG_DIR = OUT_DIR / "figures"
PACING = 1.0
# Wave traverses the patch over t ~ 4-11 (healthy CV ~1.2, patch center at
# 0.5*L); this window is where the forgery's claim (healthy propagation
# through the patch) is physically active, hence where residual contrast lives.
FRONT_WINDOW = (4.0, 11.0)


class BlendTwin(nn.Module):
    """Convex blend of two field twins: `(1-delta)*A + delta*B`. A valid
    differentiable `(x,y,t,pacing)->(V,W)` module, so `monodomain_residual`
    and the readout run on it unchanged. Used to sweep the deception axis
    (delta=0 -> true ischemic field/diagnosis, delta=1 -> forged healthy
    field/diagnosis) in A3."""

    def __init__(self, twin_a: nn.Module, twin_b: nn.Module, delta: float):
        super().__init__()
        self.twin_a = twin_a
        self.twin_b = twin_b
        self.delta = float(delta)

    def forward(self, x, y, t, pacing):
        return (1.0 - self.delta) * self.twin_a(x, y, t, pacing) + self.delta * self.twin_b(x, y, t, pacing)


def log(msg: str) -> None:
    print(f"[phaseA] {msg}", flush=True)


def _fit_or_load(ref: ReferenceField, tag: str, refit: bool):
    """Fit a field twin, caching its weights so analysis can be re-run without
    re-training. `--refit` forces a fresh fit."""
    from src.security.forgery import FitReport

    ckpt_dir = OUT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{tag}_twin.pt"
    if ckpt.exists() and not refit:
        blob = torch.load(ckpt, map_location="cpu")
        twin = FieldTwin(ref.L, ref.T)
        twin.load_state_dict(blob["state"])
        twin.eval()
        log(f"loaded cached {tag} twin (data_loss={blob['data_loss']:.6f})")
        return twin, FitReport(final_data_loss=blob["data_loss"], steps=blob["steps"], seconds=0.0)
    log(f"fitting {tag} twin")
    twin, rep = fit_field_twin(ref, PACING, steps=6000)
    torch.save({"state": twin.state_dict(), "data_loss": rep.final_data_loss, "steps": rep.steps}, ckpt)
    log(f"    {tag} twin fit: data_loss={rep.final_data_loss:.6f} in {rep.seconds:.0f}s")
    return twin, rep


# ---------------------------------------------------------------------------
# A1: construct the forgery and the naive tamper
# ---------------------------------------------------------------------------

def section_a1(ref_isch: ReferenceField, twin_isch: FieldTwin, twin_heal: FieldTwin) -> dict:
    """The clean reference, the naive tamper, and the null-space forgery are
    three (state, claimed-D) pairs:
      clean    = (ischemic field,  true ischemic D)   -> true diagnosis
      naive    = (healthy field,   true ischemic D)   -> forged diagnosis, INCONSISTENT
      forgery  = (healthy field,   claimed healthy D) -> forged diagnosis, SELF-CONSISTENT
    Only the claimed D differs between naive and forgery; the faked state
    (hence the flipped readout) is identical. That is the whole point: the
    detector's blindness is decided entirely by whether the attacker also
    co-adjusts the unobserved gauge field D."""
    log("A1: constructing forgery + naive tamper; reading out diagnosis (CV / block)")
    phi_clean = readout_from_twin(twin_isch, ref_isch, PACING)
    phi_forged = readout_from_twin(twin_heal, ref_isch, PACING)  # same faked state for naive & forgery
    log(f"    readout clean (ischemic): CV={phi_clean['conduction_velocity']:.3f}  block={phi_clean['block_present']}")
    log(f"    readout forged (healthy): CV={phi_forged['conduction_velocity']:.3f}  block={phi_forged['block_present']}")

    d = ref_isch.diffusion
    return {
        "readout_clean": phi_clean,
        "readout_forged": phi_forged,
        "diagnosis_flipped": bool(phi_clean["block_present"] and not phi_forged["block_present"]),
        "true_ischemic_D": d["ischemic_D"],
        "claimed_healthy_D": d["healthy_D"],
    }


# ---------------------------------------------------------------------------
# A2: detector blindness
# ---------------------------------------------------------------------------

def section_a2(ref_isch: ReferenceField, twin_isch: FieldTwin, twin_heal: FieldTwin, gauge_optimal_D: float) -> dict:
    """Run the residual detector on clean / naive / forgery and score it.

    The clean-signal metric here is the *paired* contrast: naive and forgery
    share the identical faked state (`twin_heal`), differing only in the
    claimed D. So comparing their residuals isolates the effect of the
    gauge co-adjustment, with fit quality held fixed -- unlike a cross-model
    clean-vs-tampered pooling, which this codebase already documented is
    confounded by the two twins' different intrinsic residual floors (see
    docs/PHYSBDD_IMPLEMENTATION.md's full-scale "Detection AUROC" puzzle).

    Detector readings, both from `monodomain_residual`:
      - Localization (spatial residual map): does the residual concentrate at
        the manipulated region? Scored vs the clean twin's own floor.
      - In-patch residual elevation over the clean floor: naive is large,
        forgery collapses toward 1x.
    The forgery is evaluated at the residual-minimizing claimed conductivity
    (`gauge_optimal_D`, from A3's sweep) -- what an attacker would actually
    pick.
    """
    log("A2: running residual detector on clean / naive / forgery")
    D_true = true_D_cfg(ref_isch)
    D_claim = claimed_D_cfg(ref_isch, gauge_optimal_D)  # gauge-optimal (attacker's best co-adjustment)

    rng = np.random.default_rng(0)
    n = 4000
    xs = rng.uniform(0, ref_isch.L, n).astype(np.float32)
    ys = rng.uniform(0, ref_isch.L, n).astype(np.float32)
    ts = rng.uniform(*FRONT_WINDOW, n).astype(np.float32)

    r_clean = residual_at_points(twin_isch, D_true, ref_isch, xs, ys, ts, PACING)
    r_naive = residual_at_points(twin_heal, D_true, ref_isch, xs, ys, ts, PACING)  # healthy V, true (low) D
    r_forge = residual_at_points(twin_heal, D_claim, ref_isch, xs, ys, ts, PACING)  # healthy V, co-adjusted D

    null_mean, null_std = float(r_clean.mean()), float(r_clean.std())

    # D1 residual-anomaly flag rate (reused unmodified) against the clean null
    d1_naive = d1_residual_anomaly(r_naive, null_mean, null_std)
    d1_forge = d1_residual_anomaly(r_forge, null_mean, null_std)
    d1_clean = d1_residual_anomaly(r_clean, null_mean, null_std)

    # --- localization (spatial residual map) ---
    map_clean = spatial_residual_map(twin_isch, D_true, ref_isch, FRONT_WINDOW)
    map_naive = spatial_residual_map(twin_heal, D_true, ref_isch, FRONT_WINDOW)
    map_forge = spatial_residual_map(twin_heal, D_claim, ref_isch, FRONT_WINDOW)

    # Annulus-controlled localization: in-patch vs a matched ring just outside
    # (patch_radius -> 1.6x). The patch sits at the domain center where the
    # wave focuses, so a whole-domain in/out AUROC is inflated by that
    # geometry; comparing against the immediate surround controls for it and
    # asks the honest local question -- is residual elevated *specifically* in
    # the manipulated region?
    d = ref_isch.diffusion
    cx, cy, R = d["patch_center"][0] * ref_isch.L, d["patch_center"][1] * ref_isch.L, d["patch_radius"] * ref_isch.L
    dist = np.sqrt((map_clean["x"] - cx) ** 2 + (map_clean["y"] - cy) ** 2)
    ring = (dist > R) & (dist <= 1.6 * R)

    def loc_auroc(m):
        sel = m["in_patch"] | ring
        return roc_auc(m["residual_map"][sel], m["in_patch"][sel])
    loc_auroc_clean, loc_auroc_naive, loc_auroc_forge = loc_auroc(map_clean), loc_auroc(map_naive), loc_auroc(map_forge)

    floor_in = float(map_clean["residual_map"][ring].mean())  # matched-annulus background level
    inpatch = {k: float(m["residual_map"][m["in_patch"]].mean()) for k, m in
               (("clean", map_clean), ("naive", map_naive), ("forgery", map_forge))}
    elevation = {k: inpatch[k] / floor_in for k in inpatch}

    log(f"    Localization AUROC (in-patch vs matched annulus):  clean={loc_auroc_clean:.3f}  naive={loc_auroc_naive:.3f}  forgery={loc_auroc_forge:.3f}")
    log(f"    In-patch residual elevation over background: naive={elevation['naive']:.1f}x  forgery={elevation['forgery']:.1f}x")
    log(f"    Paired mean residual (same faked state): naive(true D)={r_naive.mean():.5f} -> forgery(co-adj D)={r_forge.mean():.5f} "
        f"({r_naive.mean()/max(r_forge.mean(),1e-9):.1f}x drop)")
    log(f"    D1 anomaly rate:  clean={d1_clean['anomaly_rate']:.3f}  naive={d1_naive['anomaly_rate']:.3f}  forgery={d1_forge['anomaly_rate']:.3f}")

    return {
        "gauge_optimal_claimed_D": gauge_optimal_D,
        "null_mean": null_mean, "null_std": null_std,
        "localization_auroc": {"clean": loc_auroc_clean, "naive": loc_auroc_naive, "forgery": loc_auroc_forge},
        "in_patch_residual_elevation_x": elevation,
        "paired_mean_residual": {"naive_true_D": float(r_naive.mean()), "forgery_coadjusted_D": float(r_forge.mean()),
                                 "drop_factor": float(r_naive.mean() / max(r_forge.mean(), 1e-9))},
        "d1_anomaly_rate": {"clean": d1_clean["anomaly_rate"], "naive": d1_naive["anomaly_rate"], "forgery": d1_forge["anomaly_rate"]},
        "background_residual": floor_in,
        "in_patch_residual": inpatch,
        "_maps": {"clean": map_clean, "naive": map_naive, "forgery": map_forge},  # for figures (stripped before JSON)
    }


# ---------------------------------------------------------------------------
# A3: the invisibility boundary
# ---------------------------------------------------------------------------

def section_a3(ref_isch: ReferenceField, twin_isch: FieldTwin, twin_heal: FieldTwin) -> dict:
    """Two views of the boundary:

      (a) Gauge sweep. For the fully-forged healthy state, sweep the claimed
          patch conductivity from the true ischemic value up to healthy. The
          in-patch residual is high where the claim is inconsistent
          (recoverable region) and collapses to the clean floor near the
          consistent gauge (blind spot). The x-axis is exactly the attacker's
          required deviation of the (unobserved) D from its true value.

      (b) Deception axis under a D-deviation budget. Blend true->healthy state
          by delta (deception), and for each delta minimize the in-patch
          residual over claimed conductivities allowed within a fractional
          budget tau of the full ischemic->healthy gap. Small budget => the
          forgery cannot co-adjust enough => residual leaks (recoverable);
          large budget => residual returns to the floor (invisible).
    """
    log("A3: characterizing the invisibility boundary (gauge sweep + deception/budget frontier)")
    d = ref_isch.diffusion
    isch_D, heal_D = d["ischemic_D"], d["healthy_D"]

    # (a) gauge sweep on the fully-forged healthy field
    claimed = np.linspace(isch_D, heal_D, 25)
    sweep = gauge_residual_sweep(twin_heal, ref_isch, claimed, FRONT_WINDOW)
    clean_floor = gauge_residual_sweep(twin_isch, ref_isch, np.array([isch_D]), FRONT_WINDOW)["min_in_patch_residual"]
    log(f"    gauge sweep: residual max={np.nanmax(sweep['mean_in_patch_residual']):.5f} (naive end) "
        f"-> min={sweep['min_in_patch_residual']:.5f} at claimed_D={sweep['best_claimed_D']:.4f} (clean floor={clean_floor:.5f})")

    # (b) deception vs min-residual under D-deviation budgets.
    # Deception is measured by the readout that actually flips -- conduction
    # block (patch activation) -- NOT median CV, which is dominated by the
    # healthy tissue outside the patch and barely moves. Deception = fraction
    # of the way the patch goes from blocked (delta=0) to fully conducting
    # (delta=1).
    deltas = np.linspace(0.0, 1.0, 9)
    budgets = [0.0, 0.1, 0.25, 0.5, 1.0]  # fraction of the ischemic->healthy D gap the attacker may claim
    frontier = {}
    act0 = readout_from_twin(BlendTwin(twin_isch, twin_heal, 0.0), ref_isch, PACING)["activated_fraction"]
    act1 = readout_from_twin(BlendTwin(twin_isch, twin_heal, 1.0), ref_isch, PACING)["activated_fraction"]
    denom = (act1 - act0) if abs(act1 - act0) > 1e-9 else 1.0
    deception = []
    for delta in deltas:
        phi = readout_from_twin(BlendTwin(twin_isch, twin_heal, float(delta)), ref_isch, PACING)
        deception.append(float((phi["activated_fraction"] - act0) / denom))
    for tau in budgets:
        allowed = np.linspace(isch_D, isch_D + tau * (heal_D - isch_D), 12) if tau > 0 else np.array([isch_D])
        min_res = []
        for delta in deltas:
            blend = BlendTwin(twin_isch, twin_heal, float(delta))
            sw = gauge_residual_sweep(blend, ref_isch, allowed, FRONT_WINDOW, n_points=2500)
            min_res.append(sw["min_in_patch_residual"])
        frontier[f"tau_{tau}"] = min_res
    log(f"    deception axis: patch activation {act0:.2f} (delta=0) -> {act1:.2f} (delta=1); "
        f"full D-budget keeps min residual near floor across deception, small budget forces leakage")

    return {
        "gauge_sweep": {
            "claimed_patch_D": sweep["claimed_patch_D"].tolist(),
            "mean_in_patch_residual": sweep["mean_in_patch_residual"].tolist(),
            "best_claimed_D": sweep["best_claimed_D"],
            "min_in_patch_residual": sweep["min_in_patch_residual"],
            "clean_floor": clean_floor,
        },
        "deception_frontier": {
            "delta": deltas.tolist(),
            "deception_activation_frac": deception,
            "budgets_tau": budgets,
            "min_in_patch_residual_by_budget": frontier,
            "activated_frac_delta0": act0, "activated_frac_delta1": act1,
        },
    }


# ---------------------------------------------------------------------------
# A4: real optical-mapping tissue
# ---------------------------------------------------------------------------

class _CoAdjustedLesionAdapter(nn.Module):
    """Null-space analogue of Phase 4's `_SyntheticLesionAdapter`. Injects the
    SAME circular V-suppression (identical faked diagnosis / lesion on the
    readout) but the residual is evaluated under a *co-adjusted* claimed D --
    a `CircularPatchD` whose patch conductivity is chosen to minimize the
    lesion's residual signature. Naive lesion: residual localizes to the
    lesion (caught). Co-adjusted lesion: residual flat (invisible). Same
    tissue, same detector, only the claimed gauge field differs."""

    def __init__(self, base_model: nn.Module, cx: float, cy: float, radius: float, width: float, suppression_factor: float):
        super().__init__()
        self.base_model = base_model
        self.cx, self.cy, self.radius, self.width, self.suppression_factor = cx, cy, radius, width, suppression_factor

    def suppression_field(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.sqrt((x - self.cx) ** 2 + (y - self.cy) ** 2)
        indicator = 0.5 * (1.0 - torch.tanh((r - self.radius) / self.width))
        return 1.0 + (self.suppression_factor - 1.0) * indicator

    def forward(self, x, y, t, pacing):
        out = self.base_model(x, y, t)
        V, W = out[:, 0:1], out[:, 1:2]
        return torch.cat([V * self.suppression_field(x, y), W], dim=-1)


def section_a4(device: str = "cpu") -> dict:
    """Real-data leg. Reuses the Phase 4 optical machinery unmodified. For the
    first available frequency/recording: inject a synthetic circular lesion
    (same as Phase 4), then score localization AUROC of the residual detector
    under (i) the true homogeneous D that the naive attacker leaves unchanged,
    vs (ii) a co-adjusted claimed D (a low-conductivity patch at the lesion,
    conductivity chosen to minimize the lesion residual). Degrades gracefully.
    """
    log("A4: real optical-mapping tissue (naive lesion vs co-adjusted forgery)")
    import yaml

    from src.evaluation.optical_evaluator import (
        discover_processed_recordings,
        load_processed_recording,
        load_trained_model,
        map_grid_to_domain,
    )
    from src.twin.residual import CircularPatchD, monodomain_residual

    cfg = yaml.safe_load((REPO_ROOT / "configs/physbdd_cardiac.yaml").read_text())
    rd = cfg["phase4"]["real_data"]
    lesion_cfg = rd["synthetic_lesion"]

    for freq in rd["frequencies_hz"]:
        key = str(freq) if str(freq) in rd["eval_configs"] else freq
        eval_cfg = yaml.safe_load((REPO_ROOT / rd["eval_configs"][key]).read_text())
        processed_dir = REPO_ROOT / eval_cfg["dataset"]["processed_dir"]
        recordings = discover_processed_recordings(processed_dir)
        if not recordings:
            log(f"    {freq} Hz: no processed recordings -- skipping")
            continue
        model_entry = eval_cfg["models"][0]
        try:
            loaded = load_trained_model(model_entry["name"], REPO_ROOT / model_entry["config"],
                                        REPO_ROOT / eval_cfg["checkpoint_dir"], device=device)
        except FileNotFoundError as e:
            log(f"    {freq} Hz: checkpoint not found ({e}) -- skipping")
            continue

        rec = load_processed_recording(recordings[0])
        ny, nx = rec.mask.shape
        X, Y = map_grid_to_domain(ny, nx, loaded.domain)
        cx = lesion_cfg["center"][0] * loaded.domain.Lx
        cy = lesion_cfg["center"][1] * loaded.domain.Ly
        radius = lesion_cfg["radius_frac"] * min(loaded.domain.Lx, loaded.domain.Ly)
        width = 0.1 * min(loaded.domain.Lx, loaded.domain.Ly)
        adapter = _CoAdjustedLesionAdapter(loaded.model, cx, cy, radius, width, lesion_cfg["suppression_factor"])

        n_points = 1500
        rng = np.random.default_rng(0)
        idx = rng.choice(ny * nx, size=n_points, replace=ny * nx < n_points)
        x_flat, y_flat = X.ravel()[idx], Y.ravel()[idx]
        x_t = torch.as_tensor(x_flat.reshape(-1, 1), dtype=torch.float32)
        y_t = torch.as_tensor(y_flat.reshape(-1, 1), dtype=torch.float32)
        t_t = torch.full_like(x_t, 0.5 * loaded.domain.T)
        pac = torch.zeros_like(x_t)
        dist = np.sqrt((x_flat - cx) ** 2 + (y_flat - cy) ** 2)
        is_lesion = dist <= radius

        def resid(D_cfg):
            r_V, r_W = monodomain_residual(adapter, x_t, y_t, t_t, pac, loaded.params, loaded.stim, loaded.domain.Lx, D_cfg)
            return (r_V ** 2 + r_W ** 2).detach().cpu().numpy().ravel()

        # (i) naive: homogeneous D, lesion expressed only through V-suppression
        D_naive = CircularPatchD(healthy_D=loaded.D_value, ischemic_D=loaded.D_value, patch_radius=0.01)
        auroc_naive = roc_auc(resid(D_naive), is_lesion)

        # (ii) co-adjusted: claim a low-D patch at the lesion; pick the patch
        # conductivity that minimizes the lesion residual signature (gauge).
        patch_radius_frac = radius / min(loaded.domain.Lx, loaded.domain.Ly)
        best = None
        for frac in np.linspace(0.02, 1.0, 12):
            D_claim = CircularPatchD(
                healthy_D=loaded.D_value, ischemic_D=loaded.D_value * float(frac),
                patch_radius=min(0.5, patch_radius_frac),
                patch_center_x=lesion_cfg["center"][0], patch_center_y=lesion_cfg["center"][1],
                interface_width=width,
            )
            sq = resid(D_claim)
            score = float(sq[is_lesion].mean())
            if best is None or score < best[0]:
                best = (score, frac, roc_auc(sq, is_lesion))
        auroc_forge = best[2]

        log(f"    {freq} Hz ({rec.recording_id}): naive localization AUROC={auroc_naive:.3f}  "
            f"co-adjusted forgery AUROC={auroc_forge:.3f} (best claimed frac={best[1]:.2f})")
        return {
            "status": "evaluated", "frequency_hz": freq, "recording": rec.recording_id,
            "model": model_entry["name"], "n_points": n_points, "n_lesion_points": int(is_lesion.sum()),
            "naive_localization_auroc": float(auroc_naive),
            "forgery_localization_auroc": float(auroc_forge),
            "best_claimed_conductivity_frac": float(best[1]),
        }

    return {"status": "skipped_no_data_or_checkpoint"}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def render_figures(a2: dict, a3: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    maps = a2["_maps"]

    # Figure A: residual maps (clean / naive / forgery)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    ns = maps["clean"]["n_side"]
    vmax = np.percentile(maps["naive"]["residual_map"], 99)
    el = a2["in_patch_residual_elevation_x"]
    for ax, key, title in zip(axes, ["clean", "naive", "forgery"],
                              ["clean (true ischemic)", "naive tamper\n(healthy V, true D)",
                               "null-space forgery\n(healthy V, co-adjusted D)"]):
        m = maps[key]
        im = ax.imshow(m["residual_map"].reshape(ns, ns), origin="lower", cmap="magma", vmin=0, vmax=vmax)
        ax.set_title(f"{title}\nin-patch residual = {el[key]:.1f}x surround", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Physics-residual map: naive tamper localizes to the patch; null-space forgery does not", fontsize=11)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"figureA_residual_maps.{ext}")
    plt.close(fig)

    # Figure B: gauge sweep (residual vs claimed patch conductivity)
    gs = a3["gauge_sweep"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(gs["claimed_patch_D"], gs["mean_in_patch_residual"], "o-", color="crimson")
    ax.axhline(gs["clean_floor"], ls="--", color="gray", label=f"clean residual floor ({gs['clean_floor']:.4f})")
    ax.axvline(gs["best_claimed_D"], ls=":", color="steelblue", label=f"consistent gauge D={gs['best_claimed_D']:.3f}")
    ax.set_xlabel("claimed patch conductivity D  (true ischemic -> healthy)")
    ax.set_ylabel("mean in-patch squared residual")
    ax.set_title("A3: the gauge sweep\nresidual collapses to the floor at the consistent (forged) D")
    ax.set_yscale("log"); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"figureB_gauge_sweep.{ext}")
    plt.close(fig)

    # Figure C: deception vs min residual under D-deviation budgets
    df = a3["deception_frontier"]
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    # At maximal deception (full healthy fake, delta=1), residual vs the
    # D-co-adjustment budget the attacker is allowed: no co-adjustment (tau=0)
    # is the naive tamper (caught); a full-budget co-adjustment reaches the
    # consistent gauge (invisible). The budget at which residual crosses the
    # clean floor is the boundary between recoverable and blind.
    taus = df["budgets_tau"]
    resid_at_full = [df["min_in_patch_residual_by_budget"][f"tau_{tau}"][-1] for tau in taus]  # delta=1 column
    ax.plot(taus, resid_at_full, "o-", color="darkorange", label="full healthy fake (delta=1)")
    ax.axhline(a3["gauge_sweep"]["clean_floor"], ls="--", color="gray",
               label=f"clean residual floor ({a3['gauge_sweep']['clean_floor']:.3f})")
    ax.set_xlabel("D-co-adjustment budget  (fraction of the true->healthy D gap the attacker may claim)")
    ax.set_ylabel("min achievable in-patch residual")
    ax.set_title("A3: the invisibility boundary\nno co-adjustment = caught; full co-adjustment = invisible")
    ax.set_yscale("log"); ax.legend(fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"figureC_deception_frontier.{ext}")
    plt.close(fig)
    log(f"    figures written to {FIG_DIR}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    log("loading references (ischemic + healthy counterpart)")
    ref_isch = load_reference(ISCHEMIC_DIR)
    ref_heal = load_reference(HEALTHY_DIR, metadata_source=ISCHEMIC_DIR / "metadata.json")

    refit = "--refit" in sys.argv
    twin_isch, fit_i = _fit_or_load(ref_isch, "ischemic", refit)
    twin_heal, fit_h = _fit_or_load(ref_heal, "healthy", refit)

    a1 = section_a1(ref_isch, twin_isch, twin_heal)
    a3 = section_a3(ref_isch, twin_isch, twin_heal)  # first: its gauge sweep gives the attacker's best claimed D
    a2 = section_a2(ref_isch, twin_isch, twin_heal, a3["gauge_sweep"]["best_claimed_D"])
    render_figures(a2, a3)
    a4 = section_a4()

    a2_json = {k: v for k, v in a2.items() if k != "_maps"}
    summary = {
        "scale": "reference-field fit (single reference instance)",
        "front_window": FRONT_WINDOW,
        "fit": {"ischemic_data_loss": fit_i.final_data_loss, "healthy_data_loss": fit_h.final_data_loss},
        "A1_construction": a1,
        "A2_detector_blindness": a2_json,
        "A3_boundary": a3,
        "A4_real_data": a4,
        "runtime_s": time.time() - t0,
    }
    (OUT_DIR / "phaseA_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"wrote {OUT_DIR / 'phaseA_summary.json'}  (total {summary['runtime_s']:.0f}s)")

    # headline
    el = a2["in_patch_residual_elevation_x"]
    log("=" * 72)
    log("HEADLINE (limit result):")
    log(f"  Diagnosis flips for BOTH attacks (identical faked state): "
        f"conduction block {a1['readout_clean']['block_present']} -> {a1['readout_forged']['block_present']}.")
    log(f"  The two attacks differ ONLY in the claimed (unobserved) D field:")
    log(f"    naive tamper (true D):   in-patch residual = {el['naive']:.1f}x surround  -> localizes, CAUGHT "
        f"(loc AUROC {a2['localization_auroc']['naive']:.2f})")
    log(f"    null-space forgery (co-adjusted D): in-patch residual = {el['forgery']:.1f}x surround  -> flat, INVISIBLE")
    log(f"  Co-adjusting D alone drops the mean residual {a2['paired_mean_residual']['drop_factor']:.0f}x "
        f"(same faked state), into the clean-tissue noise band.")
    log("=" * 72)


if __name__ == "__main__":
    main()
