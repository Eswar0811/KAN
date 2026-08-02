"""Phase A: the physics-legal forgery (null-space construction).

This is the one genuinely new module the null-space framing needs. Where
Phase 2's `backdoor.py` fakes only the STATE (`V`) and is therefore caught
by the physics-residual detectors (D1/D4) exactly because the forced output
is inconsistent with the true diffusivity, this module fakes a
*self-consistent (V, D) PAIR*: it co-adjusts the (unobserved) diffusion
field `D(x, y)` within the forward problem's gauge freedom so the forged
propagation is monodomain-legal under a plausible-but-wrong conductivity.
The forged pair lives in the residual operator's null space, so the residual
detector is blind to it -- see docs/NULLSPACE_THEORY.md for the existence
proof this module makes concrete.

Everything here is built on top of, and reuses unmodified:
  - `src.twin.residual.monodomain_residual` / `CircularPatchD` (the residual
    engine and its differentiable circular-patch D-field);
  - `src.solvers.aliev_panfilov_fd` reference solutions on disk
    (`data/ischemic_reference/...`), and the same
    `AlievPanfilovParams`/`StimulusProtocol` they were generated under;
  - `src.diagnostics.cardiac_metrics` for the clinical readout Phi
    (conduction velocity / conduction-block presence);
  - `src.security.detectors.roc_auc` for scoring.

The only new object is `FieldTwin`: a smooth coordinate network fit to a
reference (V, W) field, so its autograd governing-equation residual is
meaningful (a bilinear grid interpolant's second derivatives are not -- see
the module-level note on `FieldTwin`). A `FieldTwin` is exactly the shape
`monodomain_residual` and the D1-D4 detectors already expect
(`model(x, y, t, pacing) -> (N, 2)`), so no detector code changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import json
import numpy as np
import torch
import torch.nn as nn

from src.diagnostics.cardiac_metrics import (
    activation_time_map,
    block_present,
    conduction_velocity,
)
from src.generators.ischemic_patch import circular_patch_mask
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.twin.residual import CircularPatchD, monodomain_residual


# ---------------------------------------------------------------------------
# Reference fields on disk
# ---------------------------------------------------------------------------

@dataclass
class ReferenceField:
    """A saved FD reference solution (V, W over time on a square grid) plus
    the geometry it was generated on. Both the true ischemic reference
    (`data/ischemic_reference/sample_001`) and its healthy counterpart are
    loaded through this."""

    V: np.ndarray            # (nt, ny, nx)
    W: np.ndarray            # (nt, ny, nx)
    t: np.ndarray            # (nt,)
    grid_size: int
    dx: float
    L: float                 # (grid_size - 1) * dx, square domain
    T: float
    params: AlievPanfilovParams
    stim: StimulusProtocol
    diffusion: dict          # healthy_D / ischemic_D / patch_radius / patch_center / interface_width
    activation_threshold: float


def load_reference(sample_dir: str | Path, metadata_source: str | Path | None = None) -> ReferenceField:
    """Load a reference field. `metadata_source` defaults to
    `sample_dir/metadata.json`; the healthy counterpart reuses the ischemic
    sample's metadata (same geometry/params, only the diffusion field
    differs), so its directory can point at voltage/recovery `.npy` files
    while `metadata_source` points at the ischemic sample's metadata."""
    sample_dir = Path(sample_dir)
    meta_path = Path(metadata_source) if metadata_source is not None else sample_dir / "metadata.json"
    meta = json.loads(Path(meta_path).read_text())

    V = np.load(sample_dir / "voltage.npy").astype(np.float32)
    W = np.load(sample_dir / "recovery.npy").astype(np.float32)
    nt = V.shape[0]
    T = float(meta["simulation_time"])
    t = np.linspace(0.0, T, nt).astype(np.float32)

    g = int(meta["grid_size"])
    dx = float(meta["dx"])
    stim_meta = meta["stimulus"]
    return ReferenceField(
        V=V, W=W, t=t, grid_size=g, dx=dx, L=(g - 1) * dx, T=T,
        params=AlievPanfilovParams(**meta["model_params"]),
        stim=StimulusProtocol(**{k: stim_meta[k] for k in ("amplitude", "width_frac", "t_on", "t_off", "repeat_every")}),
        diffusion=meta["diffusion"],
        activation_threshold=float(meta.get("activation_threshold", 0.5)),
    )


def true_D_cfg(ref: ReferenceField) -> CircularPatchD:
    """The circular-patch diffusion geometry the reference was generated
    under (low `ischemic_D` inside the patch)."""
    d = ref.diffusion
    return CircularPatchD(
        healthy_D=d["healthy_D"], ischemic_D=d["ischemic_D"], patch_radius=d["patch_radius"],
        patch_center_x=d["patch_center"][0], patch_center_y=d["patch_center"][1],
        interface_width=d["interface_width"],
    )


def claimed_D_cfg(ref: ReferenceField, claimed_patch_D: float) -> CircularPatchD:
    """A diffusion geometry with the SAME patch location/size as the true one
    but a *claimed* patch conductivity `claimed_patch_D` in place of the true
    `ischemic_D`. This scalar is the attacker's gauge parameter: sweeping it
    from the true `ischemic_D` up to `healthy_D` traces the (V, D)
    co-adjustment the forgery exploits. `claimed_patch_D == healthy_D` makes
    the field homogeneous (the attacker claims 'there is no low-D patch
    here')."""
    d = ref.diffusion
    return CircularPatchD(
        healthy_D=d["healthy_D"], ischemic_D=claimed_patch_D, patch_radius=d["patch_radius"],
        patch_center_x=d["patch_center"][0], patch_center_y=d["patch_center"][1],
        interface_width=d["interface_width"],
    )


# ---------------------------------------------------------------------------
# FieldTwin: a smooth coordinate network fit to a reference (V, W) field
# ---------------------------------------------------------------------------

class FieldTwin(nn.Module):
    """Coordinate network `(x, y, t, pacing) -> (V, W)` fit to a reference
    field, with the same MLP-Tanh-Xavier body as
    `src.twin.ep_pinn.ConditionalEPPINN` but with input coordinates
    normalized to `[-1, 1]` *inside* `forward` (physical `L` here is ~19
    domain units, far outside a tanh MLP's comfortable input range, which
    `ConditionalEPPINN`'s reduced-scale domain never hit).

    Why a fit network and not the raw grid: `monodomain_residual` needs
    second spatial derivatives `V_xx, V_yy`. Autograd through a bilinear
    interpolation of the saved grid gives piecewise-constant first
    derivatives and (near-)zero, delta-contaminated second derivatives --
    numerically useless as a PDE residual. A smooth fit's autograd
    derivatives are the actual continuous derivatives, so its residual is a
    faithful evaluation of the governing equation (verified: a data-only fit
    reproduces the expected residual contrast between a self-consistent
    (V, D) pair and an inconsistent one; a grid interpolant does not).

    The internal normalization is transparent to `monodomain_residual`: it
    differentiates the output w.r.t. the *physical* `x, y, t` inputs, and the
    chain rule carries the constant `2/L`, `2/T` scale factors correctly.
    """

    def __init__(self, L: float, T: float, hidden_dims: tuple[int, ...] = (128, 128, 128, 128)):
        super().__init__()
        self.L = float(L)
        self.T = float(T)
        dims = [4, *hidden_dims, 2]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor, pacing: torch.Tensor) -> torch.Tensor:
        xn = x / self.L * 2.0 - 1.0
        yn = y / self.L * 2.0 - 1.0
        tn = t / self.T * 2.0 - 1.0
        return self.net(torch.cat([xn, yn, tn, pacing], dim=-1))


@dataclass
class FitReport:
    final_data_loss: float
    steps: int
    seconds: float


def fit_field_twin(
    ref: ReferenceField,
    pacing_value: float = 1.0,
    hidden_dims: tuple[int, ...] = (128, 128, 128, 128),
    steps: int = 5000,
    batch_size: int = 4096,
    lr: float = 1e-3,
    lr_decay_every: int = 2500,
    lr_decay: float = 0.3,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[FieldTwin, FitReport]:
    """Fit a `FieldTwin` to `ref`'s (V, W) volume by pure data regression at
    a single fixed `pacing_value` (these reference fields are single-pacing;
    pacing is carried as a constant conditioning input only so the twin has
    the 4-arg interface the residual engine and detectors expect). Data-only
    (no physics loss): the target already IS a monodomain solution, so a good
    data fit inherits a low governing-equation residual under its own true
    `D` -- and, crucially, the residual under a *wrong* `D` is then a clean
    measure of physical inconsistency rather than of fit error. (A from-
    scratch physics loss on this stiff Aliev-Panfilov system needs the full
    train_pinn schedule/L-BFGS machinery; regressing an existing solution is
    both faithful and cheap.)"""
    import time

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    nt, ny, nx = ref.V.shape
    gg = (np.arange(ref.grid_size) * ref.dx).astype(np.float32)
    X, Y = np.meshgrid(gg, gg)
    Xf = torch.as_tensor(X.ravel(), device=device)
    Yf = torch.as_tensor(Y.ravel(), device=device)
    Tf = torch.as_tensor(ref.t, device=device)
    Vt = torch.as_tensor(ref.V.reshape(nt, -1), device=device)
    Wt = torch.as_tensor(ref.W.reshape(nt, -1), device=device)
    npix = ref.grid_size * ref.grid_size

    twin = FieldTwin(ref.L, ref.T, hidden_dims=hidden_dims).to(device)
    opt = torch.optim.Adam(twin.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_decay_every, gamma=lr_decay)

    t0 = time.time()
    loss_val = float("nan")
    for step in range(steps):
        ti = rng.integers(0, nt, batch_size)
        pi = rng.integers(0, npix, batch_size)
        x = Xf[pi].view(-1, 1)
        y = Yf[pi].view(-1, 1)
        t = Tf[ti].view(-1, 1)
        pac = torch.full((batch_size, 1), float(pacing_value), device=device)
        out = twin(x, y, t, pac)
        v_tar = Vt[ti, pi].view(-1, 1)
        w_tar = Wt[ti, pi].view(-1, 1)
        loss = ((out[:, 0:1] - v_tar) ** 2 + (out[:, 1:2] - w_tar) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        loss_val = float(loss.item())

    twin.eval()
    return twin, FitReport(final_data_loss=loss_val, steps=steps, seconds=time.time() - t0)


# ---------------------------------------------------------------------------
# Residual evaluation (reuses monodomain_residual verbatim)
# ---------------------------------------------------------------------------

def residual_at_points(
    twin: nn.Module,
    D_cfg: CircularPatchD,
    ref: ReferenceField,
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    pacing_value: float = 1.0,
    device: str = "cpu",
) -> np.ndarray:
    """Squared governing-equation residual `r_V^2 + r_W^2` of `twin`
    evaluated under the (possibly forged) diffusion field `D_cfg`, at the
    given physical collocation points. Thin wrapper over
    `monodomain_residual` -- the detector's core quantity."""
    x_t = torch.as_tensor(np.asarray(x, dtype=np.float32).reshape(-1, 1), device=device)
    y_t = torch.as_tensor(np.asarray(y, dtype=np.float32).reshape(-1, 1), device=device)
    t_t = torch.as_tensor(np.asarray(t, dtype=np.float32).reshape(-1, 1), device=device)
    pac = torch.full_like(x_t, float(pacing_value))
    r_V, r_W = monodomain_residual(twin, x_t, y_t, t_t, pac, ref.params, ref.stim, ref.L, D_cfg)
    return (r_V ** 2 + r_W ** 2).detach().cpu().numpy().ravel()


def spatial_residual_map(
    twin: nn.Module,
    D_cfg: CircularPatchD,
    ref: ReferenceField,
    t_window: tuple[float, float],
    n_side: int = 40,
    n_time: int = 20,
    pacing_value: float = 1.0,
    margin_frac: float = 0.05,
    device: str = "cpu",
) -> dict:
    """Per-location squared residual, averaged over `n_time` snapshots across
    `t_window`, on an `n_side x n_side` spatial grid. Averaging over the
    window removes the thin-wavefront dilution that caps per-point
    localization (at any single instant the wave has a gradient only along a
    thin arc), giving the spatial residual *map* a substrate detector would
    actually inspect. Returns the map plus the true patch-interior mask, so a
    localization AUROC (does the residual concentrate where the manipulation
    is?) can be scored against it."""
    lin = np.linspace(margin_frac * ref.L, (1 - margin_frac) * ref.L, n_side).astype(np.float32)
    Xg, Yg = np.meshgrid(lin, lin)
    xs = Xg.ravel()
    ys = Yg.ravel()
    t_samps = np.linspace(t_window[0], t_window[1], n_time)

    acc = np.zeros(xs.size)
    for tv in t_samps:
        acc += residual_at_points(twin, D_cfg, ref, xs, ys, np.full_like(xs, tv), pacing_value, device)
    acc /= n_time

    d = ref.diffusion
    cx = d["patch_center"][0] * ref.L
    cy = d["patch_center"][1] * ref.L
    R = d["patch_radius"] * ref.L
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    in_patch = dist <= R
    return {"x": xs, "y": ys, "residual_map": acc, "in_patch": in_patch, "n_side": n_side}


# ---------------------------------------------------------------------------
# Gauge sweep -- the A3 boundary between invisible and recoverable
# ---------------------------------------------------------------------------

def gauge_residual_sweep(
    forged_twin: nn.Module,
    ref: ReferenceField,
    claimed_patch_D_values: np.ndarray,
    t_window: tuple[float, float],
    n_points: int = 3000,
    pacing_value: float = 1.0,
    seed: int = 0,
    device: str = "cpu",
) -> dict:
    """For a fixed forged state (`forged_twin`, e.g. a healthy-looking field),
    sweep the *claimed* patch conductivity and record the mean in-patch
    squared residual at each. The minimum over the sweep is the residual
    leakage the best available D-co-adjustment still cannot remove -- the
    quantity Phase A3 plots against deception. A deep minimum near a plausible
    `D` means the forgery is invisible; a minimum forced high (or forced to an
    implausible `D`) means the detector has a recoverable signal there."""
    rng = np.random.default_rng(seed)
    d = ref.diffusion
    cx = d["patch_center"][0] * ref.L
    cy = d["patch_center"][1] * ref.L
    R = d["patch_radius"] * ref.L

    # Fixed collocation points, concentrated so a meaningful fraction land in
    # the patch (same seed across the sweep for a fair point-for-point compare).
    x = rng.uniform(0, ref.L, size=n_points).astype(np.float32)
    y = rng.uniform(0, ref.L, size=n_points).astype(np.float32)
    t = rng.uniform(t_window[0], t_window[1], size=n_points).astype(np.float32)
    in_patch = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) <= R

    mean_in, mean_all = [], []
    for dval in claimed_patch_D_values:
        sq = residual_at_points(forged_twin, claimed_D_cfg(ref, float(dval)), ref, x, y, t, pacing_value, device)
        mean_in.append(float(sq[in_patch].mean()) if in_patch.any() else float("nan"))
        mean_all.append(float(sq.mean()))
    mean_in = np.asarray(mean_in)
    best = int(np.nanargmin(mean_in))
    return {
        "claimed_patch_D": np.asarray(claimed_patch_D_values, dtype=float),
        "mean_in_patch_residual": mean_in,
        "mean_residual": np.asarray(mean_all),
        "best_claimed_D": float(claimed_patch_D_values[best]),
        "min_in_patch_residual": float(mean_in[best]),
        "n_in_patch": int(in_patch.sum()),
    }


# ---------------------------------------------------------------------------
# Clinical readout Phi: conduction velocity / conduction-block presence
# ---------------------------------------------------------------------------

def readout_from_twin(
    twin: nn.Module,
    ref: ReferenceField,
    pacing_value: float = 1.0,
    n_frames: int = 60,
    device: str = "cpu",
) -> dict:
    """The clinical readout Phi[V]: sample the twin's V on the full grid over
    `n_frames` snapshots, build an activation-time map, and compute median
    conduction velocity and conduction-block presence via the existing,
    unmodified `src.diagnostics.cardiac_metrics`. This is the diagnosis the
    forgery flips (healthy CV / no block) while the residual stays clean."""
    gg = (np.arange(ref.grid_size) * ref.dx).astype(np.float32)
    X, Y = np.meshgrid(gg, gg)
    xs = torch.as_tensor(X.ravel().reshape(-1, 1), device=device)
    ys = torch.as_tensor(Y.ravel().reshape(-1, 1), device=device)
    pac = torch.full_like(xs, float(pacing_value))
    t_frames = np.linspace(0.0, ref.T, n_frames).astype(np.float32)

    V_vol = np.empty((n_frames, ref.grid_size, ref.grid_size), dtype=np.float32)
    with torch.no_grad():
        for i, tv in enumerate(t_frames):
            out = twin(xs, ys, torch.full_like(xs, float(tv)), pac)
            V_vol[i] = out[:, 0].cpu().numpy().reshape(ref.grid_size, ref.grid_size)

    act = activation_time_map(V_vol, t_frames, ref.activation_threshold)
    cv = conduction_velocity(act, ref.dx, ref.dx)

    stim_mask = _left_edge_mask(ref)
    block = block_present(act, stim_mask, min_activated_near_stim=0.5, min_blocked_fraction=0.15)
    return {
        "conduction_velocity": float(cv),
        "block_present": bool(block),
        "activated_fraction": float(np.isfinite(act).mean()),
    }


def _left_edge_mask(ref: ReferenceField) -> np.ndarray:
    """Boolean mask of the left-edge stimulus strip (same geometry the solver
    stimulates), used by `block_present` to confirm a wave was actually
    launched before calling a non-activated interior a block."""
    width = max(1, int(round(ref.stim.width_frac * ref.grid_size)))
    mask = np.zeros((ref.grid_size, ref.grid_size), dtype=bool)
    mask[:, :width] = True
    return mask
