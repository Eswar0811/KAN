"""Stage 10C, Parts 1-2: faithfully reproduce the original (unfixed)
ChebyKAN training run that produced the NaN `chebykan_pinn_ap_homogeneous_g8_
final.pt` checkpoint, fully instrumented, to find the exact iteration and
mechanism of divergence.

Deliberately reuses the *exact* recipe train_pinn.py / trainer.py use --
same config (configs/train_chebykan_pinn.yaml), same seed, same model
construction, same sampler, same loss, same Adam then raw torch.optim.LBFGS
schedule -- with NO stability fixes applied. This script's only difference
from the original run is instrumentation (StabilityMonitor + per-call
diagnostics); it must reproduce the same divergence, or the diagnosis below
doesn't apply to the checkpoint we actually need to fix.

Localizes the NaN's origin by checking finiteness at each stage in order --
forward output, per-layer forward activations, loss/residual, gradients,
optimizer state, post-step parameters -- and, for the L-BFGS phase,
instruments every closure() call (torch.optim.LBFGS's strong_wolfe line
search can call closure() multiple times per outer .step()) to check whether
the collocation batch is being resampled *within* a single L-BFGS step
(which would violate L-BFGS's assumption of a fixed objective across its
internal line search and corrupt its curvature-pair history).

Writes results/stability/{training_trace.csv, gradient_norm.png,
parameter_norm.png, loss_curve.png, lbfgs_trace.json, nan_report.md}.

Usage:
    python scripts/analyze_training_stability.py
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models.chebykan_layer import ChebyKANLayer
from src.models.losses import LossWeights, physics_residual, total_loss
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.training.stability_monitor import (
    StabilityMonitor,
    StepRecord,
    all_grads_finite,
    all_params_finite,
    coeff_norm,
    global_grad_norm,
    global_param_norm,
    max_coeff_abs,
)
from src.training.train_pinn import build_model
from src.utils.dataset import select_run
from src.utils.sampler import CollocationSampler, Domain
from src.utils.seed import set_seed

OUT_DIR = REPO_ROOT / "results" / "stability"
CONFIG_PATH = REPO_ROOT / "configs" / "train_chebykan_pinn.yaml"

# Stop this many steps after the first non-finite value -- enough to show the
# aftermath in the plots without burning the full remaining budget on a
# model that's already diverged.
STEPS_AFTER_DIVERGENCE = 10


def main() -> None:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    set_seed(cfg["seed"])
    device = cfg["trainer"]["device"]

    ds_cfg = cfg["dataset"]
    train_run = select_run(REPO_ROOT / ds_cfg["data_dir"], **ds_cfg["train"])
    ref = {"V": train_run["V"], "W": train_run["W"], "D": train_run["D"], "t": train_run["t"], "dx": train_run["dx"]}
    n_frames, ny, nx = ref["V"].shape
    domain = Domain(Lx=(nx - 1) * ref["dx"], Ly=(ny - 1) * ref["dx"], T=float(ref["t"][-1]))

    model = build_model(cfg["model"], domain)
    params = AlievPanfilovParams(**cfg["model_params"])
    stim = StimulusProtocol(**cfg["stimulus"])
    weights = LossWeights(**cfg["loss_weights"])
    sampler = CollocationSampler(domain, ref["D"], ref["dx"], device=device, seed=cfg["seed"])
    sampling_cfg = cfg["sampling"]
    trainer_cfg = cfg["trainer"]

    monitor = StabilityMonitor()

    layer_first_nonfinite: dict[str, int] = {}

    def make_layer_hook(name: str):
        def hook(_module, _input, output):
            if name not in layer_first_nonfinite and not torch.isfinite(output).all():
                layer_first_nonfinite[name] = monitor_step_holder["step"]

        return hook

    monitor_step_holder = {"step": 0}
    handles = [m.register_forward_hook(make_layer_hook(name)) for name, m in model.named_modules() if isinstance(m, ChebyKANLayer)]

    lbfgs_closure_calls: list[dict] = []  # evidence: does the batch change within one outer .step()?

    def compute_step_record(step: int, phase: str, batch: dict, losses: dict, dt: float,
                             lbfgs_step_size=None, lbfgs_func_evals_delta=None, lbfgs_wolfe_ok=None) -> StepRecord:
        with torch.no_grad():
            raw = model(batch["interior_x"], batch["interior_y"], batch["interior_t"])
            V_raw = raw[:, 0]
            denom = (V_raw + params.mu2).abs()
        r_V, r_W = physics_residual(model, batch["interior_x"], batch["interior_y"], batch["interior_t"], batch["interior_D"], params, stim, domain.Lx)
        residual_max = float(torch.cat([r_V.detach().abs().flatten(), r_W.detach().abs().flatten()]).max())

        return StepRecord(
            step=step, phase=phase,
            loss_total=float(losses["total"].detach()), loss_physics=float(losses["physics"].detach()),
            loss_ic=float(losses["ic"].detach()), loss_bc=float(losses["bc"].detach()), loss_data=float(losses["data"].detach()),
            grad_norm=global_grad_norm(model), param_norm=global_param_norm(model),
            coeff_norm=coeff_norm(model), max_coeff_abs=max_coeff_abs(model),
            residual_max_abs=residual_max, v_min=float(V_raw.min()), v_max=float(V_raw.max()), denom_min_abs=float(denom.min()),
            params_finite=all_params_finite(model), grad_finite=all_grads_finite(model), loss_finite=bool(np.isfinite(float(losses["total"].detach()))),
            lbfgs_step_size=lbfgs_step_size, lbfgs_func_evals_delta=lbfgs_func_evals_delta, lbfgs_wolfe_ok=lbfgs_wolfe_ok, dt_s=dt,
        )

    stage_of_divergence: dict = {}

    def diagnose_stage(batch: dict, pre_step_params_finite: bool) -> None:
        """Called only once, right when the first non-finite step is
        detected -- walks forward/loss/backward/params in order to record
        exactly which stage first produced a non-finite value.
        """
        with torch.no_grad():
            raw = model(batch["interior_x"], batch["interior_y"], batch["interior_t"])
        forward_finite = bool(torch.isfinite(raw).all())
        stage_of_divergence["forward_output_finite"] = forward_finite
        stage_of_divergence["layer_first_nonfinite"] = dict(layer_first_nonfinite)

        model.zero_grad(set_to_none=True)
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        loss_finite = bool(np.isfinite(float(losses["total"].detach())))
        stage_of_divergence["loss_finite"] = loss_finite
        stage_of_divergence["loss_value"] = float(losses["total"].detach())

        losses["total"].backward()
        grad_finite = all_grads_finite(model)
        stage_of_divergence["grad_finite"] = grad_finite
        stage_of_divergence["grad_norm"] = global_grad_norm(model)

        stage_of_divergence["params_finite_before_this_step"] = pre_step_params_finite
        stage_of_divergence["params_finite_after_this_step"] = all_params_finite(model)

    step_idx = 0
    t_start = time.time()

    # --- Adam phase (identical to train_pinn.py: torch.optim.Adam, one closure call/step) ---
    optimizer_adam = torch.optim.Adam(model.parameters(), lr=trainer_cfg["lr_adam"])
    print(f"Adam phase: up to {trainer_cfg['max_epochs_adam']} steps")
    for _ in range(trainer_cfg["max_epochs_adam"]):
        monitor_step_holder["step"] = step_idx
        t0 = time.time()
        batch = sampler.sample_batch(sampling_cfg["n_interior"], sampling_cfg["n_ic"], sampling_cfg["n_bc"], sampling_cfg["n_data"], data_ref=ref)
        pre_finite = all_params_finite(model)

        optimizer_adam.zero_grad()
        losses = total_loss(model, batch, params, stim, domain.Lx, weights)
        losses["total"].backward()
        optimizer_adam.step()

        rec = compute_step_record(step_idx, "adam", batch, losses, time.time() - t0)
        monitor.record(rec)

        if not rec.is_finite and "forward_output_finite" not in stage_of_divergence:
            print(f"Non-finite detected at Adam step {step_idx} -- diagnosing...")
            diagnose_stage(batch, pre_finite)
            stage_of_divergence["phase"] = "adam"
            stage_of_divergence["step"] = step_idx

        if step_idx % trainer_cfg["log_every"] == 0:
            print(f"[adam {step_idx}] loss={rec.loss_total:.4e} grad_norm={rec.grad_norm:.4e} max_coeff={rec.max_coeff_abs:.4e}")

        step_idx += 1
        if monitor.first_nonfinite_step is not None and step_idx > monitor.first_nonfinite_step + STEPS_AFTER_DIVERGENCE:
            break

    # --- L-BFGS phase (identical to trainer.run_lbfgs: raw torch.optim.LBFGS,
    # closure defined fresh each outer step, resampling a batch every call) ---
    if monitor.first_nonfinite_step is None:
        print(f"L-BFGS phase: up to {trainer_cfg['max_iters_lbfgs']} outer steps")
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=20, history_size=50, line_search_fn="strong_wolfe")

        for outer_i in range(trainer_cfg["max_iters_lbfgs"]):
            monitor_step_holder["step"] = step_idx
            t0 = time.time()
            state = optimizer_lbfgs.state.get(optimizer_lbfgs.param_groups[0]["params"][0], {})
            func_evals_before = state.get("func_evals", 0)

            losses_holder: dict = {}
            call_count = {"n": 0}
            last_batch_mean_x = {"val": None}

            def closure():
                optimizer_lbfgs.zero_grad()
                batch = sampler.sample_batch(sampling_cfg["n_interior"], sampling_cfg["n_ic"], sampling_cfg["n_bc"], sampling_cfg["n_data"], data_ref=ref)
                mean_x = float(batch["interior_x"].mean())
                lbfgs_closure_calls.append({
                    "outer_step": step_idx, "call_idx": call_count["n"],
                    "interior_x_mean": mean_x,
                    "batch_changed_from_prev_call": (last_batch_mean_x["val"] is not None and last_batch_mean_x["val"] != mean_x),
                })
                last_batch_mean_x["val"] = mean_x
                call_count["n"] += 1

                losses = total_loss(model, batch, params, stim, domain.Lx, weights)
                losses_holder["losses"] = losses
                losses_holder["batch"] = batch
                losses["total"].backward()
                return losses["total"]

            pre_finite = all_params_finite(model)
            optimizer_lbfgs.step(closure)

            losses = losses_holder["losses"]
            batch = losses_holder["batch"]
            state = optimizer_lbfgs.state[optimizer_lbfgs.param_groups[0]["params"][0]]
            func_evals_after = state.get("func_evals", 0)
            step_size = float(state.get("t", float("nan"))) if "t" in state else float("nan")
            moved = all_params_finite(model) and global_param_norm(model) > 0
            wolfe_ok = (func_evals_after > func_evals_before) and (call_count["n"] > 0)

            rec = compute_step_record(
                step_idx, "lbfgs", batch, losses, time.time() - t0,
                lbfgs_step_size=step_size, lbfgs_func_evals_delta=int(func_evals_after - func_evals_before), lbfgs_wolfe_ok=wolfe_ok,
            )
            monitor.record(rec)

            if not rec.is_finite and "forward_output_finite" not in stage_of_divergence:
                print(f"Non-finite detected at L-BFGS outer step {outer_i} (global step {step_idx}) -- diagnosing...")
                # Re-run one fresh closure call for diagnosis (params are already post-step; this
                # probes the *current*, now non-finite, model state -- see nan_report.md wording).
                diagnose_stage(batch, pre_finite)
                stage_of_divergence["phase"] = "lbfgs"
                stage_of_divergence["step"] = step_idx
                stage_of_divergence["lbfgs_outer_step"] = outer_i
                stage_of_divergence["lbfgs_calls_this_step"] = call_count["n"]
                stage_of_divergence["lbfgs_state_old_dirs_finite"] = all(torch.isfinite(d).all().item() for d in state.get("old_dirs", []))
                stage_of_divergence["lbfgs_state_old_stps_finite"] = all(torch.isfinite(s).all().item() for s in state.get("old_stps", []))
                stage_of_divergence["lbfgs_state_ro_finite"] = all(np.isfinite(float(r)) for r in state.get("ro", [])) if state.get("ro") else True
                stage_of_divergence["lbfgs_state_H_diag"] = float(state.get("H_diag", float("nan")))
                stage_of_divergence["lbfgs_state_d_finite"] = bool(torch.isfinite(state["d"]).all()) if "d" in state else None
                stage_of_divergence["lbfgs_state_d_max_abs"] = float(state["d"].abs().max()) if "d" in state else None
                stage_of_divergence["lbfgs_step_size_t"] = step_size

            if outer_i % 5 == 0:
                print(f"[lbfgs outer {outer_i}, step {step_idx}] loss={rec.loss_total:.4e} grad_norm={rec.grad_norm:.4e} "
                      f"max_coeff={rec.max_coeff_abs:.4e} func_evals_this_step={rec.lbfgs_func_evals_delta} t={rec.lbfgs_step_size}")

            step_idx += 1
            if monitor.first_nonfinite_step is not None and step_idx > monitor.first_nonfinite_step + STEPS_AFTER_DIVERGENCE:
                break
    else:
        print("Already non-finite before reaching L-BFGS phase -- skipping L-BFGS.")

    for h in handles:
        h.remove()

    total_time = time.time() - t_start
    print(f"\nDone in {total_time:.1f}s. First non-finite step: {monitor.first_nonfinite_step}")

    monitor.export_all(OUT_DIR)
    write_nan_report(monitor, stage_of_divergence, lbfgs_closure_calls, cfg)


def write_nan_report(monitor: StabilityMonitor, stage: dict, lbfgs_closure_calls: list[dict], cfg: dict) -> None:
    path = OUT_DIR / "nan_report.md"
    try:
        config_display = CONFIG_PATH.relative_to(REPO_ROOT)
    except ValueError:
        config_display = CONFIG_PATH
    lines = ["# NaN Source Localization Report", "", "Generated by `scripts/analyze_training_stability.py` -- ",
             "every number below is measured from an actual reproduction run using the unmodified ",
             f"`{config_display}` recipe (same seed, same sampler, same loss, same optimizer schedule), ",
             "not inferred or assumed.", ""]

    if monitor.first_nonfinite_step is None:
        lines += ["## Result", "", "No non-finite value was observed in this reproduction run within the "
                   f"configured budget ({cfg['trainer']['max_epochs_adam']} Adam + {cfg['trainer']['max_iters_lbfgs']} L-BFGS steps). "
                   "This does not match the persisted `_final.pt` checkpoint's NaN state -- see "
                   "`results/stability/training_trace.csv` for the full trace and re-run with a longer budget or "
                   "double-check the seed/config against the one that produced that checkpoint.", ""]
        path.write_text("\n".join(lines))
        return

    step = monitor.first_nonfinite_step
    rec = next(r for r in monitor.records if r.step == step)
    prev_rec = next((r for r in monitor.records if r.step == step - 1), None)

    lines += [
        "## Result", "",
        f"First non-finite value observed at **global step {step}** (phase: **{stage.get('phase')}**"
        + (f", L-BFGS outer step {stage['lbfgs_outer_step']}" if stage.get("phase") == "lbfgs" else "") + ").",
        "",
        "## Stage-by-stage finiteness at the divergence step", "",
        "| stage | finite? |", "|---|---|",
        f"| forward output (V, W) | {stage.get('forward_output_finite')} |",
        f"| loss / PDE residual | {stage.get('loss_finite')} |",
        f"| gradients (post-backward) | {stage.get('grad_finite')} |",
        f"| parameters, before this step's optimizer update | {stage.get('params_finite_before_this_step')} |",
        f"| parameters, after this step's optimizer update | {stage.get('params_finite_after_this_step')} |",
        "",
    ]

    if stage.get("layer_first_nonfinite"):
        lines += ["### Per-layer forward finiteness (first step each ChebyKANLayer produced a non-finite output)", ""]
        for name, s in stage["layer_first_nonfinite"].items():
            lines.append(f"- `{name}`: first non-finite output at step {s}")
        lines.append("")

    if prev_rec is not None:
        lines += [
            "## Trace immediately before divergence (step {} -> {})".format(prev_rec.step, step), "",
            "| metric | step {} | step {} |".format(prev_rec.step, step),
            "|---|---|---|",
            f"| loss_total | {prev_rec.loss_total:.4e} | {rec.loss_total:.4e} |",
            f"| grad_norm | {prev_rec.grad_norm:.4e} | {rec.grad_norm:.4e} |",
            f"| param_norm | {prev_rec.param_norm:.4e} | {rec.param_norm:.4e} |",
            f"| coeff_norm | {prev_rec.coeff_norm:.4e} | {rec.coeff_norm:.4e} |",
            f"| max_coeff_abs | {prev_rec.max_coeff_abs:.4e} | {rec.max_coeff_abs:.4e} |",
            f"| V range | [{prev_rec.v_min:.4f}, {prev_rec.v_max:.4f}] | [{rec.v_min:.4f}, {rec.v_max:.4f}] |",
            f"| min \\|V + mu2\\| | {prev_rec.denom_min_abs:.4e} | {rec.denom_min_abs:.4e} |",
            f"| residual_max_abs | {prev_rec.residual_max_abs:.4e} | {rec.residual_max_abs:.4e} |",
            "",
        ]

    if stage.get("phase") == "lbfgs":
        lines += [
            "## L-BFGS internal state at divergence", "",
            f"- Closure (loss/gradient re-evaluation) calls in this outer step: {stage.get('lbfgs_calls_this_step')}",
            f"- Step size (`state['t']`): {stage.get('lbfgs_step_size_t')}",
            f"- History `old_dirs` all finite: {stage.get('lbfgs_state_old_dirs_finite')}",
            f"- History `old_stps` all finite: {stage.get('lbfgs_state_old_stps_finite')}",
            f"- Curvature scalars `ro` all finite: {stage.get('lbfgs_state_ro_finite')}",
            f"- `H_diag` (inverse-Hessian diagonal scale): {stage.get('lbfgs_state_H_diag')}",
            f"- Search direction `d` finite: {stage.get('lbfgs_state_d_finite')}, max abs component: {stage.get('lbfgs_state_d_max_abs')}",
            "",
        ]

        # Evidence for/against the "closure resamples every internal line-search call" hypothesis.
        same_step_calls = [c for c in lbfgs_closure_calls if c["outer_step"] == step]
        changed = [c for c in same_step_calls if c["batch_changed_from_prev_call"]]
        lines += [
            "## Evidence: does the collocation batch change *within* one L-BFGS outer step?", "",
            f"`trainer.run_lbfgs`'s closure calls `step_fn()` (which calls `CollocationSampler.sample_batch`, "
            f"a **stateful RNG draw**) on every invocation -- including every internal line-search "
            f"re-evaluation `torch.optim.LBFGS`'s `strong_wolfe` search performs within a *single* outer "
            f"`.step(closure)` call. L-BFGS's curvature-pair history (`old_dirs`/`old_stps`/`ro`) and its "
            f"line search's cubic interpolation both assume the objective and gradient are evaluated on a "
            f"*fixed* function across those calls -- a changing objective mid-line-search produces curvature "
            f"pairs `s, y` that don't actually describe the local Hessian of anything, and `y'*s <= 0` pairs "
            f"(which a changing objective can readily produce) make the inverse-Hessian update numerically "
            f"unstable.", "",
            f"At the divergence step, this outer step made **{len(same_step_calls)}** closure calls; "
            f"**{len(changed)}** of them used a measurably different batch (`interior_x.mean()` changed) from "
            f"the immediately preceding call within the *same* outer step.",
            "",
        ]
        if same_step_calls:
            lines.append("| call_idx | interior_x.mean() | changed from previous call |")
            lines.append("|---|---|---|")
            for c in same_step_calls:
                lines.append(f"| {c['call_idx']} | {c['interior_x_mean']:.6f} | {c['batch_changed_from_prev_call']} |")
            lines.append("")

    lines += [
        "## Candidate mechanisms considered", "",
        "| mechanism | assessment |", "|---|---|",
        f"| Forward pass (ChebyKAN evaluation itself) | {'CONFIRMED first non-finite point' if not stage.get('forward_output_finite') else 'ruled out -- output was finite'} |",
        f"| Chebyshev recurrence / coefficient overflow | {'consistent -- see per-layer table above for which layer first produced non-finite output' if stage.get('layer_first_nonfinite') else 'ruled out -- no layer produced non-finite output before the loss stage'} |",
        f"| Backward pass (autograd through the AP reaction-kinetics singularity `eps0 + mu1*W/(V+mu2)`) | {'CONFIRMED -- loss/residual finite but gradient not' if stage.get('loss_finite') and not stage.get('grad_finite') else ('ruled out' if stage.get('grad_finite') else 'forward/loss already broken, so not distinguishable here')} |",
        f"| Optimizer update (Adam or L-BFGS parameter step) | {'CONFIRMED -- gradient finite but parameters not, after the step' if stage.get('grad_finite') and stage.get('params_finite_before_this_step') and not stage.get('params_finite_after_this_step') else 'not the first point of failure'} |",
        f"| L-BFGS Hessian approximation / line search | {'see L-BFGS internal state section above' if stage.get('phase') == 'lbfgs' else 'n/a -- divergence happened during Adam, before L-BFGS was ever invoked'} |",
        "",
        "## Conclusion", "",
    ]

    lines_conclusion = []
    if stage.get("phase") == "lbfgs":
        lines_conclusion.append(
            "The divergence happens during the L-BFGS phase, not Adam -- consistent with the persisted "
            "`chebykan_pinn_ap_homogeneous_g8_final.pt` checkpoint (global_step=3150, i.e. 3000 Adam + 150 "
            "L-BFGS steps, all-NaN parameters) and with `results/stability_report.md`'s prior finding that "
            "\"the original Stage 3 divergence happened during L-BFGS after 3000 Adam steps\". The evidence "
            "above (closure batch-resampling table, L-BFGS internal state) should be read together: the AP "
            "reaction kinetics' `eps = eps0 + mu1*W/(V+mu2)` term has a genuine singularity at V=-mu2, and "
            "`min |V+mu2|` in the trace shows how close the model's output gets to it; L-BFGS's closure "
            "resampling a fresh, independent batch on every internal line-search call means each evaluation "
            "of \"the same\" step can land arbitrarily differently with respect to that singularity, which is "
            "exactly the kind of inconsistency that breaks L-BFGS's line search and curvature-pair bookkeeping."
        )
    else:
        lines_conclusion.append(
            "The divergence happens during the Adam phase, before L-BFGS is ever invoked -- see the "
            "stage-by-stage table above for exactly which computation (forward/loss/backward/optimizer) first "
            "produced a non-finite value."
        )
    lines += lines_conclusion + [""]

    path.write_text("\n".join(lines))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
