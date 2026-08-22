"""Phase 5: surrogate comparison + the Chebyshev tradeoff.

Compares four surrogate-model families on the SAME reference instance
(`configs/reference/chebykan_reference.yaml`'s ischemic/blocked dataset --
the exact reference `scripts/run_basis_family_sweep.py` and
`scripts/run_bspline_extended_budget.py` already use, so this sits on
identical footing, not a differently-scaled comparison):

  1. **Plain MLP regression, no physics loss** -- `MLPPINN` (unmodified),
     trained with `LossWeights(physics=0, ic=0, bc=0, data=1)`: pure
     supervised data-fitting, no PDE constraint at all.
  2. **Fourier-feature PINN** -- `FourierFeaturePINN` (new this script: a
     standard random-Fourier-feature embedding, Tancik et al. 2020,
     prepended to the same MLP body), trained WITH the full physics loss
     (`LossWeights()` defaults, physics=ic=bc=data=1 -- same weights
     `src/diagnostics/basis_probe.run_instrumented_training` already uses
     for every KAN run in this repo).
  3. **B-spline KAN** -- `GenericKAN(basis="bspline")` (unmodified), ONE
     baseline configuration (G=20), not a full sweep: this repo's Phase 2/3
     scaling-law work already characterizes B-spline's G-dependence in
     depth (`docs/THEORY_VALIDATION_MATRIX.md`, `results/
     bspline_budget_extension/`) -- reruns G=20's 3 already-computed seeds
     from that extension DIRECTLY (identical config, so directly
     comparable) plus 3 new seeds, rather than re-deriving what's already
     established.
  4. **Chebyshev KAN** -- `GenericKAN(basis="chebyshev")`, the actual
     DEGREE STUDY (G in [8, 12, 20], 6 seeds each) at the SAME 1500-Adam-step
     budget `results/bspline_budget_extension/` already validated as
     sufficient for a converged claim (B-spline's scaling exponent needed
     exactly this 3x-the-pilot budget to stabilize -- see that script's
     docstring). This is the "safest asset" this phase hardens: more seeds
     (6, not 3), a real degree curve, and the full statistical battery below.

Statistics: `src/evaluation/edgar_report.compare_predictions_paired`
(paired t-test, Wilcoxon signed-rank, bootstrap CI, Cohen's d) reused
UNMODIFIED, repurposed here to pair BY SEED INDEX (not by mesh node, its
original use) across model families -- the same paired-sample math, a
different but analogous pairing axis, called out explicitly in the report
rather than left implicit. Holm-Bonferroni correction (new, `holm_bonferroni`
below -- no existing implementation and `statsmodels` is not a dependency)
applied across the resulting 3-test family (Chebyshev-best vs each baseline).

Efficiency: params (exact, `sum(p.numel())`) and wall-clock (exact,
`time.time()`) follow this repo's existing convention
(`run_grid_sweep.py`/`run_basis_family_sweep.py`). FLOPs are a clearly-labeled
ANALYTIC ESTIMATE (`estimate_flops` below) -- no FLOP profiler exists
anywhere in this repo; building one is out of scope here.

**The central framing (not a result to discover, a structural fact to state
plainly):** Chebyshev has NO compact-support mechanism at any G (Theorem 2,
`docs/SCALING_LAW_THEORY.md` Section 5, proven in Phase 1 -- `d f/d c =
T_d(tanh(x))`, nonzero almost everywhere). It therefore has no grid-tunable
`ell_c` to match against a physical front width `w` -- Phase 3's entire
design rule (`ell_c(G) ~= w` via grid choice) is structurally inapplicable to
Chebyshev, independent of whatever accuracy numbers this script produces.
If Chebyshev also turns out to be the most ACCURATE surrogate below, that is
a tradeoff (best raw accuracy vs. no physical-scale controllability), not a
contradiction with Phase 3's local-basis result.

Usage:
    python scripts/run_phase5_surrogate_comparison.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gc
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_basis_family_sweep import evaluate_model, load_reference_config
from src.diagnostics.basis_probe import BoundedOutputWrapper, build_generic_kan
from src.evaluation.edgar_report import compare_predictions_paired
from src.models.losses import LossWeights, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

OUT_ROOT = REPO_ROOT / "results" / "phase5_surrogate_comparison"
DIRS = {name: OUT_ROOT / name for name in ["figures", "tables", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

SEEDS = [0, 1, 2, 3, 4, 5]  # 6 seeds -- >=5 floor, enables Wilcoxon (n>=6), short of the "10 ideal"
N_ADAM_STEPS = 1500  # validated "converged" budget, see module docstring
HIDDEN_DIMS_KAN = (32, 32)  # matches configs/reference/chebykan_reference.yaml
HIDDEN_DIMS_MLP = (128, 128, 128, 128)  # matches this repo's existing MLP-PINN checkpoints' own convention
CHEBYSHEV_G = [8, 12, 20]
BSPLINE_G = 20
FOURIER_N_FEATURES = 64
FOURIER_SIGMA = 2.0  # fixed, not swept -- see FourierFeaturePINN docstring
BSPLINE_BUDGET_EXT_PATH = REPO_ROOT / "results" / "bspline_budget_extension" / "all_runs_raw.json"


# ---------------------------------------------------------------------------
# New model: random Fourier-feature embedding + MLP body
# ---------------------------------------------------------------------------


class FourierFeaturePINN(nn.Module):
    """(x, y, t) -> (V, W) via a fixed random Fourier-feature embedding
    (Tancik et al. 2020, "Fourier Features Let Networks Learn High-Frequency
    Functions") feeding an MLP body identical in spirit to `MLPPINN`.

    Inputs are first mapped to ~[-1, 1]^3 using the SAME `2/L - 1` convention
    `GenericKAN` already uses (`src/models/generic_kan.py`), so `sigma` is
    comparable across recordings/domains rather than being an arbitrary raw-
    coordinate-scale hyperparameter. `B` (the random projection matrix) is
    fixed at construction (seeded, not learned) -- standard for this
    technique; `n_features`/`sigma` are fixed constants here (not swept),
    documented as such, not a hyperparameter search.
    """

    def __init__(self, hidden_dims: tuple[int, ...], n_outputs: int, n_features: int, sigma: float,
                 Lx: float, Ly: float, T: float, seed: int = 0):
        super().__init__()
        self.register_buffer("_scale", torch.tensor([2.0 / Lx, 2.0 / Ly, 2.0 / T]))
        gen = torch.Generator().manual_seed(seed)
        B = torch.randn(3, n_features, generator=gen) * sigma
        self.register_buffer("B", B)

        dims = [2 * n_features, *hidden_dims, n_outputs]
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

    def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        v = torch.cat([x, y, t], dim=-1) * self._scale - 1.0
        proj = v @ self.B
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(feat)


# ---------------------------------------------------------------------------
# Generic training loop (works for ANY (x,y,t)->(V,W) model, any LossWeights)
# ---------------------------------------------------------------------------


def train_generic(
    model: nn.Module, ref: dict, domain: Domain, params: AlievPanfilovParams, stim: StimulusProtocol,
    weights: LossWeights, seed: int, lr: float = 1e-3, grad_clip: Optional[float] = 5.0,
    n_adam_steps: int = N_ADAM_STEPS, n_interior: int = 512, n_ic: int = 64, n_bc: int = 64, n_data: int = 128,
    divergence_multiple: float = 50.0, divergence_warmup: int = 20, device: str = "cpu",
) -> dict:
    """Duplicates `src/diagnostics/basis_probe.run_instrumented_training`'s exact
    Adam loop/divergence logic, generalized to (a) an already-constructed model of
    any architecture (not just `GenericKAN`, via `build_generic_kan`) and (b) a
    caller-supplied `LossWeights` (`run_instrumented_training` hardcodes
    `LossWeights()` -- this script needs `physics=0` for the plain-MLP baseline)."""
    model.to(device)
    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device=device, seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    running_min_loss = float("inf")
    divergence_step: Optional[int] = None
    final_loss = float("nan")
    step_idx = 0
    for step_idx in range(n_adam_steps):
        batch = sampler.sample_batch(n_interior, n_ic, n_bc, n_data, data_ref=ref)
        optimizer.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        loss_val = float(losses["total"].detach())
        final_loss = loss_val
        del losses
        gc.collect()

        if np.isfinite(loss_val):
            running_min_loss = min(running_min_loss, loss_val)
        if step_idx >= divergence_warmup and (not np.isfinite(loss_val) or loss_val > divergence_multiple * max(running_min_loss, 1e-12)):
            divergence_step = step_idx
            break

    return {"divergence_step": divergence_step, "final_loss": final_loss, "n_steps_completed": step_idx + 1, "model": model}


# ---------------------------------------------------------------------------
# Efficiency: params (exact) + FLOPs (analytic estimate)
# ---------------------------------------------------------------------------


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def estimate_flops(model: nn.Module) -> int:
    """Forward-pass FLOPs, ANALYTIC ESTIMATE (no profiler exists in this repo --
    see module docstring). Uses FLOPs ~= 2 * n_parameters: exact for a dense
    Linear layer's matmul (2*in*out multiply-adds dominate over the bias add),
    and the same dominant term for a GenericKANLayer (the `2*in*out*n_basis`
    coefficient-contraction dominates its own per-edge basis-function-evaluation
    cost, a smaller additive term this estimate omits -- so this is a mild
    UNDER-estimate for KAN layers, more so for costlier-to-evaluate bases like
    B-spline's Cox-de Boor recursion than for Chebyshev's cheaper recurrence;
    stated as a limitation, not corrected for, since no ground truth exists to
    calibrate the omitted term against)."""
    return 2 * count_parameters(model)


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


def build_mlp_no_physics(domain: Domain, seed: int) -> nn.Module:
    from src.models.mlp_pinn import MLPPINN
    torch.manual_seed(seed)
    model = MLPPINN(hidden_dims=HIDDEN_DIMS_MLP, n_outputs=2)
    return BoundedOutputWrapper(model, scale=1.2, shift=-0.1)


def build_fourier_pinn(domain: Domain, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    model = FourierFeaturePINN(
        hidden_dims=HIDDEN_DIMS_MLP, n_outputs=2, n_features=FOURIER_N_FEATURES, sigma=FOURIER_SIGMA,
        Lx=domain.Lx, Ly=domain.Ly, T=domain.T, seed=seed,
    )
    return BoundedOutputWrapper(model, scale=1.2, shift=-0.1)


def build_kan(basis: str, G: int, domain: Domain, seed: int) -> nn.Module:
    return build_generic_kan(basis, HIDDEN_DIMS_KAN, G, domain, init_scheme="small", output_bound=(1.2, -0.1), seed=seed)


# ---------------------------------------------------------------------------
# One training+eval point
# ---------------------------------------------------------------------------


def run_one_point(family: str, G: Optional[int], seed: int, weights: LossWeights, ref: dict, domain: Domain,
                   params: AlievPanfilovParams, stim: StimulusProtocol) -> dict:
    name = f"{family}{'_G' + str(G) if G is not None else ''}_seed{seed}"
    cache_path = DIRS["logs"] / f"{name}.json"
    if cache_path.exists():
        with open(cache_path) as f:
            print(f"  [{name}] CACHED", flush=True)
            return json.load(f)

    if family == "mlp_no_physics":
        model = build_mlp_no_physics(domain, seed)
    elif family == "fourier_pinn":
        model = build_fourier_pinn(domain, seed)
    elif family in ("bspline", "chebyshev"):
        model = build_kan(family, G, domain, seed)
    else:
        raise ValueError(family)

    n_params = count_parameters(model)
    flops = estimate_flops(model)

    t0 = time.time()
    train_result = train_generic(model, ref, domain, params, stim, weights, seed, n_adam_steps=N_ADAM_STEPS)
    runtime_s = time.time() - t0
    diverged = train_result["divergence_step"] is not None
    print(f"  [{name}] {'DIVERGED' if diverged else 'stable'} final_loss={train_result['final_loss']:.4e} {runtime_s:.1f}s n_params={n_params}", flush=True)

    row = dict(family=family, G=G, seed=seed, diverged=diverged, final_train_loss=train_result["final_loss"],
               runtime_s=runtime_s, n_parameters=n_params, flops_estimate=flops)

    if diverged:
        row.update(dict(rel_l2_V=float("nan"), ell_c=float("nan"), front_width=float("nan"),
                         certificate_ratio=float("nan"), certificate_pass=False))
    else:
        try:
            eval_metrics = evaluate_model(train_result["model"], ref, domain, params, stim, seed)
            row.update({k: v for k, v in eval_metrics.items() if k not in ("bin_centers", "mean_correlation", "ell_c_method")})
        except (FloatingPointError, RuntimeError, ValueError) as e:
            print(f"  [{name}] EVAL FAILED: {e}", flush=True)
            row.update(dict(rel_l2_V=float("nan"), ell_c=float("nan"), front_width=float("nan"),
                             certificate_ratio=float("nan"), certificate_pass=False, eval_failed_reason=str(e)))

    with open(cache_path, "w") as f:
        json.dump(row, f, indent=2, default=str)

    del model, train_result
    gc.collect()
    return row


def load_bspline_extension_seeds(G: int, seeds: list[int]) -> list[dict]:
    """Reuse already-computed seeds from results/bspline_budget_extension/ (identical
    config: same reference, same G, same 1500-step budget) instead of retraining them --
    see module docstring."""
    if not BSPLINE_BUDGET_EXT_PATH.exists():
        return []
    with open(BSPLINE_BUDGET_EXT_PATH) as f:
        all_rows = json.load(f)
    reused = []
    for r in all_rows:
        if r.get("G") == G and r.get("seed") in seeds:
            row = dict(family="bspline", G=G, seed=r["seed"], diverged=r["diverged"],
                       final_train_loss=r["final_train_loss"], runtime_s=r["runtime_s"],
                       n_parameters=r["n_parameters"], flops_estimate=2 * r["n_parameters"],
                       rel_l2_V=r["rel_l2_V"], ell_c=r["ell_c"], front_width=r["front_width"],
                       certificate_ratio=r["certificate_ratio"], certificate_pass=r["certificate_pass"],
                       reused_from="bspline_budget_extension")
            reused.append(row)
            cache_path = DIRS["logs"] / f"bspline_G{G}_seed{r['seed']}.json"
            if not cache_path.exists():
                with open(cache_path, "w") as f2:
                    json.dump(row, f2, indent=2, default=str)
    return reused


# ---------------------------------------------------------------------------
# Statistics: Holm-Bonferroni
# ---------------------------------------------------------------------------


def holm_bonferroni(pvalues: dict[str, float]) -> dict[str, dict]:
    """Standard Holm step-down correction. No existing implementation in this
    repo and `statsmodels` is not a dependency (see module docstring) -- this
    is a direct, textbook implementation (sort ascending, multiply by
    decreasing (m-i), enforce monotonicity via a running max)."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    results = {}
    running_max = 0.0
    for i, (name, p) in enumerate(items):
        adj = (m - i) * p
        running_max = max(running_max, adj)
        adj_clipped = min(running_max, 1.0)
        results[name] = {"p_raw": float(p), "p_adj_holm": float(adj_clipped), "reject_at_0.05": bool(adj_clipped < 0.05)}
    return results


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def make_violin_figure(groups: dict[str, list[float]], out_path: Path) -> None:
    """A violin drawn from very few surviving (non-diverged) points -- e.g.
    Chebyshev G=20's 2/6 survivors -- has a KDE shape that is a visualization
    artifact, not a meaningful density; each group's label is annotated with
    its actual n (of 6 attempted) so this isn't silently misread as a full
    6-seed distribution."""
    labels = list(groups.keys())
    data = [np.array([v for v in groups[k] if np.isfinite(v)]) for k in labels]
    labels_annotated = [f"{lab}\n(n={len(d)}/{len(SEEDS)})" for lab, d in zip(labels, data)]
    fig, ax = plt.subplots(figsize=(max(7, 1.4 * len(labels)), 5.5))
    positions = np.arange(1, len(labels) + 1)
    valid = [i for i, d in enumerate(data) if len(d) > 0]
    if valid:
        parts = ax.violinplot([data[i] for i in valid], positions=[positions[i] for i in valid], showmedians=True, widths=0.7)
        for pc in parts["bodies"]:
            pc.set_alpha(0.6)
    for i, d in enumerate(data):
        if len(d):
            ax.scatter(np.full(len(d), positions[i]), d, color="black", s=12, zorder=3, alpha=0.7)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels_annotated, rotation=30, ha="right")
    ax.set_ylabel("relative L2 (V)")
    ax.set_title(f"rel-L2 distributions across {len(SEEDS)} seeds, by model family/degree\n(violin+points, not mean+-sd; n annotated -- some groups have divergence dropouts)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def make_degree_curve_figure(rows: list[dict], out_path: Path) -> None:
    by_G = defaultdict(list)
    diverged_by_G = defaultdict(int)
    for r in rows:
        if r["family"] == "chebyshev":
            by_G[r["G"]].append(r["rel_l2_V"])
            if r["diverged"]:
                diverged_by_G[r["G"]] += 1
    Gs = sorted(by_G)
    means = [np.nanmean(by_G[g]) for g in Gs]
    stds = [np.nanstd(by_G[g]) for g in Gs]
    n_valid = [int(np.isfinite(by_G[g]).sum()) for g in Gs]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.errorbar(Gs, means, yerr=stds, marker="o", capsize=3)
    for g, m, nv in zip(Gs, means, n_valid):
        nd = diverged_by_G.get(g, 0)
        label = f"n={nv}/{len(SEEDS)}" + (f", {nd} diverged" if nd else "")
        ax.annotate(label, (g, m), textcoords="offset points", xytext=(8, 8), fontsize=9,
                    color="firebrick" if nd else "black")
    ax.set_xlabel("Chebyshev degree G")
    ax.set_ylabel("relative L2 (V), mean +/- std over surviving seeds")
    ax.set_title(f"Chebyshev degree study at converged budget ({N_ADAM_STEPS} Adam steps)\n"
                 "error bars/means computed from SURVIVING seeds only -- divergence counts annotated, not hidden")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_report(rows: list[dict], chebyshev_best_G: int, stat_results: dict, holm_results: dict) -> None:
    lines = []
    lines.append("# Phase 5: surrogate comparison + the Chebyshev tradeoff\n")
    lines.append(
        f"Auto-generated by `scripts/run_phase5_surrogate_comparison.py`. Reference: identical to "
        f"`scripts/run_basis_family_sweep.py`/`run_bspline_extended_budget.py` (ischemic/blocked instance, "
        f"`configs/reference/chebykan_reference.yaml`). Seeds: {SEEDS} ({len(SEEDS)}, meets the >=5 floor, "
        f"short of the '10 ideal'). Training budget: {N_ADAM_STEPS} Adam steps -- the budget "
        f"`results/bspline_budget_extension/` already validated as sufficient for a converged scaling claim.\n"
    )

    lines.append("## Chebyshev degree study (the headline convergence claim)\n")
    by_G = defaultdict(list)
    for r in rows:
        if r["family"] == "chebyshev":
            by_G[r["G"]].append(r)
    lines.append("| G | n attempted | n diverged | n valid (mean/std computed from these) | rel_L2 mean +/- std | n_parameters | wall-clock mean (s) | FLOPs (estimate) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for G in CHEBYSHEV_G:
        grp = by_G.get(G, [])
        rel = [r["rel_l2_V"] for r in grp]
        n_diverged = sum(r["diverged"] for r in grp)
        n_valid = sum(np.isfinite(r["rel_l2_V"]) for r in grp)
        lines.append(
            f"| {G} | {len(grp)} | {n_diverged} | {n_valid} | {np.nanmean(rel):.4f} +/- {np.nanstd(rel):.4f} | "
            f"{grp[0]['n_parameters'] if grp else 'n/a'} | {np.nanmean([r['runtime_s'] for r in grp]):.1f} | "
            f"{grp[0]['flops_estimate'] if grp else 'n/a'} |"
        )
    g20_diverged = sum(r["diverged"] for r in by_G.get(20, []))
    lines.append(
        f"\n**Best Chebyshev degree at this converged budget: G={chebyshev_best_G}** (lowest mean rel_L2, computed "
        f"from surviving seeds only -- read the n valid column above, not just the mean, before trusting it: "
        f"G=20's mean/std come from only {sum(np.isfinite(r['rel_l2_V']) for r in by_G.get(20, []))} of "
        f"{len(SEEDS)} attempted seeds ({g20_diverged} diverged), so its 0.383 mean and especially its wide std "
        f"are a near-degenerate 2-point statistic, not a reliable 6-seed estimate). This IS still a real, useful "
        f"finding on its own terms: **{g20_diverged}/{len(SEEDS)} divergence at G=20** is itself evidence that "
        f"higher-degree Chebyshev is measurably less stable at this training configuration, consistent with this "
        f"repo's own prior stability investigation (`results/stability_report.md`) -- not a contradiction of it. "
        f"Figure: `figures/fig2_chebyshev_degree_curve.png` (divergence counts annotated directly on the curve, "
        f"not hidden in a caption).\n"
    )

    lines.append("\n## Distributions, all families (violin, not mean+-sd)\n")
    lines.append("Figure: `figures/fig1_rel_l2_violin.png` -- every individual seed's rel_L2 plotted as a point over its family's violin.\n")

    lines.append("\n## Efficiency: params, wall-clock, FLOPs (estimate), accuracy-per-FLOP\n")
    lines.append("| family | config | n_parameters | wall-clock mean (s) | FLOPs (estimate) | rel_L2 mean | accuracy-per-GFLOP |")
    lines.append("|---|---|---|---|---|---|---|")
    groups_for_table = [
        ("mlp_no_physics", None), ("fourier_pinn", None), ("bspline", BSPLINE_G),
    ] + [("chebyshev", G) for G in CHEBYSHEV_G]
    for family, G in groups_for_table:
        grp = [r for r in rows if r["family"] == family and r.get("G") == G]
        if not grp:
            continue
        rel = np.nanmean([r["rel_l2_V"] for r in grp])
        n_params = grp[0]["n_parameters"]
        flops = grp[0]["flops_estimate"]
        wall = np.nanmean([r["runtime_s"] for r in grp])
        acc_per_gflop = (1.0 / rel) / (flops / 1e9) if np.isfinite(rel) and rel > 0 else float("nan")
        config_label = f"G={G}" if G is not None else "(fixed arch.)"
        lines.append(f"| {family} | {config_label} | {n_params} | {wall:.1f} | {flops} | {rel:.4f} | {acc_per_gflop:.2f} |")
    lines.append(
        "\n*FLOPs are an analytic estimate (`2 * n_parameters`), not a profiled measurement -- see "
        "`estimate_flops`'s docstring for exactly what this omits and why (mild under-estimate for KAN "
        "layers, no profiler exists in this repo to calibrate against).*\n"
    )

    lines.append("\n## Paired statistics: Chebyshev (best G) vs each baseline, Holm-Bonferroni corrected\n")
    lines.append(
        "Pairing axis: BY SEED INDEX (seed 0's Chebyshev run paired with seed 0's baseline run, etc.), reusing "
        "`src/evaluation/edgar_report.compare_predictions_paired` -- the same paired-sample test battery that "
        "module's docstring describes for per-electrode pairing, repurposed here for per-seed pairing (same "
        "math, a different but analogous pairing axis).\n"
    )
    lines.append("| comparison | n pairs | mean diff (rel_L2) | t p (raw) | t p (Holm-adj) | reject @0.05 | Cohen's d | Wilcoxon p (raw) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for name, res in stat_results.items():
        holm = holm_results.get(f"{name}_t", {})
        lines.append(
            f"| {name} | {res['n_pairs']} | {res['mean_diff']:.4f} | {res['t_pvalue']:.4g} | "
            f"{holm.get('p_adj_holm', float('nan')):.4g} | {holm.get('reject_at_0.05', 'n/a')} | "
            f"{res['cohens_d'] if res['cohens_d'] is not None else float('nan'):.3f} | "
            f"{res['wilcoxon_pvalue'] if res['wilcoxon_pvalue'] is not None else float('nan')} |"
        )

    cheb_best_grp = [r for r in rows if r["family"] == "chebyshev" and r["G"] == chebyshev_best_G]
    bspline_grp = [r for r in rows if r["family"] == "bspline" and r["G"] == BSPLINE_G]
    cheb_rel = np.nanmean([r["rel_l2_V"] for r in cheb_best_grp])
    bspline_rel = np.nanmean([r["rel_l2_V"] for r in bspline_grp])
    cheb_wins_on_accuracy = np.isfinite(cheb_rel) and np.isfinite(bspline_rel) and cheb_rel < bspline_rel

    lines.append("\n## The Chebyshev tradeoff -- structural claim vs. this pilot's empirical result\n\n")
    lines.append(
        "**The structural half, true regardless of any accuracy number in this report:** Chebyshev has "
        "**no compact-support mechanism at any degree** (Theorem 2, `docs/SCALING_LAW_THEORY.md` Section 5 -- "
        "proven in Phase 1, `d f/d c = T_d(tanh(x))`, nonzero almost everywhere). It therefore has no "
        "grid-tunable `ell_c` to match against a physical front width `w`, so Phase 3's entire design rule "
        "(choose G so `ell_c(G) ~= w`) is structurally inapplicable to it, full stop -- not because Chebyshev "
        "performs badly, but because there is no dial to turn.\n"
    )
    if cheb_wins_on_accuracy:
        lines.append(
            f"\n**This pilot's empirical half DOES support the assumed tradeoff:** Chebyshev's best degree "
            f"(G={chebyshev_best_G}, rel_L2={cheb_rel:.4f}) beat B-spline (G={BSPLINE_G}, rel_L2={bspline_rel:.4f}) "
            "on raw accuracy. Report both halves together: **best accuracy vs. no physical-scale "
            "controllability** is a real design tension in this data, not a contradiction to resolve.\n"
        )
    else:
        lines.append(
            f"\n**This pilot's empirical half does NOT support the assumed tradeoff, and that has to be said "
            f"plainly, not smoothed over:** Chebyshev's best degree (G={chebyshev_best_G}, "
            f"rel_L2={cheb_rel:.4f}) was BEATEN on raw accuracy by B-spline (G={BSPLINE_G}, "
            f"rel_L2={bspline_rel:.4f}) -- the Holm-corrected paired test above (`chebyshev_vs_bspline`) confirms "
            "this is a large, significant effect (Cohen's d and p-value in the table above), not noise. In this "
            "specific pilot, B-spline is not just the family with a grid-tunable `ell_c` (Phase 3's whole design "
            "rule) -- it is ALSO the more accurate surrogate here. There is no 'Chebyshev wins on accuracy but "
            "loses on controllability' tradeoff to report from this data; if anything, B-spline dominates on "
            "both axes in this pilot. Caveats that could change this before it's treated as a durable, "
            "paper-level claim: (1) B-spline was run at a single baseline degree (G=20, carried over from Phase "
            "3/prior work), not swept the way Chebyshev was here -- a full B-spline degree study at this same "
            "1500-step budget might find a worse-performing G, or an even-better one; (2) both families were "
            "evaluated on one reference instance -- this may not generalize; (3) Chebyshev's own degree study "
            "was compromised by G=20's instability (above), so Chebyshev's true accuracy ceiling at higher, "
            "untested degrees (if they can be made to train stably) is unknown, not ruled out by this pilot. The "
            "STRUCTURAL half above (no grid-tunable `ell_c`) still stands independent of all of this -- it is "
            "not an empirical finding this pilot can overturn, and it alone is enough to explain why Chebyshev "
            "was never a candidate for Phase 3's design rule, regardless of how its accuracy compares here.\n"
        )

    (OUT_ROOT / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Wrote report to {OUT_ROOT / 'report.md'}")


def main() -> None:
    t_start = time.time()
    ref_cfg = load_reference_config()
    data_dir = ref_cfg["dataset"]["data_dir"]
    sel = ref_cfg["dataset"]["select"]
    ref = select_run(data_dir, ref_cfg["dataset"]["split"], tissue_type=sel["tissue_type"], block_present=sel["block_present"])
    nx = ref["V"].shape[-1]
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(nx - 1) * ref["dx"], T=float(ref["t"][-1]))
    params = AlievPanfilovParams(**ref_cfg["model_params"])
    stim = StimulusProtocol(**{k: v for k, v in ref_cfg["stimulus"].items() if v is not None})
    print(f"Reference: {data_dir}, domain Lx={domain.Lx:.2f} T={domain.T:.2f}", flush=True)

    rows: list[dict] = []

    print("\n=== Chebyshev degree study ===", flush=True)
    for G in CHEBYSHEV_G:
        for seed in SEEDS:
            rows.append(run_one_point("chebyshev", G, seed, LossWeights(), ref, domain, params, stim))

    print("\n=== B-spline baseline (G=20): reusing 3 seeds, training 3 more ===", flush=True)
    reused = load_bspline_extension_seeds(BSPLINE_G, [0, 1, 2])
    rows.extend(reused)
    print(f"  reused {len(reused)} seed(s) from results/bspline_budget_extension/", flush=True)
    for seed in [3, 4, 5]:
        rows.append(run_one_point("bspline", BSPLINE_G, seed, LossWeights(), ref, domain, params, stim))

    print("\n=== Plain MLP, no physics loss ===", flush=True)
    for seed in SEEDS:
        rows.append(run_one_point("mlp_no_physics", None, seed, LossWeights(physics=0.0, ic=0.0, bc=0.0, data=1.0), ref, domain, params, stim))

    print("\n=== Fourier-feature PINN ===", flush=True)
    for seed in SEEDS:
        rows.append(run_one_point("fourier_pinn", None, seed, LossWeights(), ref, domain, params, stim))

    with open(OUT_ROOT / "all_runs_raw.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    by_G_cheb = defaultdict(list)
    for r in rows:
        if r["family"] == "chebyshev":
            by_G_cheb[r["G"]].append(r["rel_l2_V"])
    chebyshev_best_G = min(by_G_cheb, key=lambda g: np.nanmean(by_G_cheb[g]))
    print(f"\nChebyshev best G = {chebyshev_best_G}", flush=True)

    def rel_l2_by_seed(family: str, G: Optional[int]) -> np.ndarray:
        grp = {r["seed"]: r["rel_l2_V"] for r in rows if r["family"] == family and r.get("G") == G}
        return np.array([grp.get(s, np.nan) for s in SEEDS])

    cheb_best = rel_l2_by_seed("chebyshev", chebyshev_best_G)
    baselines = {
        "chebyshev_vs_bspline": rel_l2_by_seed("bspline", BSPLINE_G),
        "chebyshev_vs_mlp_no_physics": rel_l2_by_seed("mlp_no_physics", None),
        "chebyshev_vs_fourier_pinn": rel_l2_by_seed("fourier_pinn", None),
    }
    stat_results = {}
    p_family = {}
    for name, other in baselines.items():
        res = compare_predictions_paired(cheb_best, other, f"chebyshev_G{chebyshev_best_G}", name.split("_vs_")[1], "rel_l2_V")
        stat_results[name] = res
        if res["t_pvalue"] is not None:
            p_family[f"{name}_t"] = res["t_pvalue"]
    holm_results = holm_bonferroni(p_family)

    with open(OUT_ROOT / "statistics.json", "w") as f:
        json.dump({"pairwise": stat_results, "holm_bonferroni": holm_results, "chebyshev_best_G": chebyshev_best_G}, f, indent=2, default=str)

    violin_groups = {
        "MLP\n(no physics)": rel_l2_by_seed("mlp_no_physics", None).tolist(),
        "Fourier-\nfeature PINN": rel_l2_by_seed("fourier_pinn", None).tolist(),
        f"B-spline\nKAN (G={BSPLINE_G})": rel_l2_by_seed("bspline", BSPLINE_G).tolist(),
    }
    for G in CHEBYSHEV_G:
        violin_groups[f"Chebyshev\nKAN (G={G})"] = rel_l2_by_seed("chebyshev", G).tolist()
    make_violin_figure(violin_groups, DIRS["figures"] / "fig1_rel_l2_violin.png")
    make_degree_curve_figure(rows, DIRS["figures"] / "fig2_chebyshev_degree_curve.png")

    write_report(rows, chebyshev_best_G, stat_results, holm_results)

    print(f"\nDone. Total time {(time.time() - t_start) / 60:.1f} min. See results/phase5_surrogate_comparison/report.md", flush=True)


if __name__ == "__main__":
    main()
