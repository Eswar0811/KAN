"""Phase 5, step 1: gather the saved files each figure reads and save the three fields not kept on disk.

Runs on Kaggle from the code bundle (inputs in kaggle/phase5_packed). Nothing is trained: the new files come from the
finite-difference solver, the surface solver, or the saved seed-0 checkpoints. See results/phase5/design.md.
"""
import io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACK = ROOT / "kaggle/phase5_packed"   # every saved result file this phase reads, copied from the earlier Kaggle runs (see sources below)
IN = ROOT / "results/phase5/inputs"

# input file -> the Kaggle run / repository file it came from (2026-12-19; nothing is retrained here)
SOURCES = {
    "boundary.json": "notebook1d06a2f0e9: planar_boundary_longrun/boundary.json",
    "table1.json": "notebook1d06a2f0e9: planar_table1/table1.json",
    "seed0.json": "notebook1d06a2f0e9: planar_table1/seed0.json",
    "inverse.json": "notebooka5e38a1121 (part 3): inverse_true_vs_alternative/summary.json (adds d_relative_error)",
    "atrium.json": "notebookb4eb22aa7f: atrium_la_sim/summary.json",
    "atrium_fields.npz": "notebookb4eb22aa7f: atrium_la_sim/fields.npz",
    "slow_family.json": "notebookae9b2ba60f, phase2_full.zip: atrium_slow_conduction/summary.json",
    "slow_twins.json": "notebookae9b2ba60f, phase2_full.zip: atrium_slow_twins/summary.json",
    "probe_v1.json": "results/phase3_v1/results.json (primary)",
    "probe_v2.json": "results/phase3_v2/results.json (exploratory)",
    "atria10.json": "phase4-ten-atria: phase4_atria.json",
    "atria_loader.json": "phase4-ten-atria: la_atria.json",
    "geometries.json": "notebooka5e38a1121 (part 3): planar_geometry_sweep/geometries.json (T=60 rule, 8 seeds)",
    "section35.json": "notebookb4eb22aa7f: section35_figs/_newfig_numbers.json (421-fold)",
    "fk.json": "notebookb4eb22aa7f: planar_second_model/fk_family.json",
    "noise.json": "notebooka138154bb5: noise_robustness/summary.json",
    "mismatch.json": "notebooka138154bb5: mismatch_fix/summary.json",
}


def gather() -> None:
    IN.mkdir(parents=True, exist_ok=True)
    for name, src in SOURCES.items():
        shutil.copyfile(PACK / name, IN / name)
        print("GOT", name, (IN / name).stat().st_size, "<-", src, flush=True)
    v1, v2 = (json.loads((IN / f"probe_{v}.json").read_text()) for v in ("v1", "v2"))
    assert v1["test"] != v2["test"], "probe_v1.json and probe_v2.json must be different designs"
    print("PROBE test b: v1", v1["test"], "v2", v2["test"], flush=True)


def planar_t60() -> None:
    from scripts.planar_boundary_longrun import load_cfg
    from src.generators.ischemic_patch import build_circular_patch_D, circular_patch_mask
    from src.solvers.aliev_panfilov_fd import (AlievPanfilovParams, AlievPanfilovSolver, SolverConfig,
                                               StimulusProtocol)
    cfg = load_cfg()
    g, dx, dt, d, T = cfg["grid_size"], cfg["dx"], cfg["dt"], cfg["diffusion"], 60.0
    D = build_circular_patch_D(g, dx, d["healthy_D"], d["ischemic_D"], d["patch_radius"], *d["patch_center"],
                               d["interface_width"])
    sc = SolverConfig(nx=g, ny=g, dx=dx, dt=dt, D_healthy=d["healthy_D"], tissue_type="homogeneous",
                      t_total=T, save_every=10**9, seed=cfg["seed"])
    solver = AlievPanfilovSolver(sc, AlievPanfilovParams(**cfg["model_params"]), StimulusProtocol(**cfg["stimulus"]),
                                 D_field_override=D)
    act, t = np.full((g, g), np.nan), 0.0
    for _ in range(int(round(T / dt)) + 1):
        act[np.isnan(act) & (solver.V >= cfg["activation_threshold"])] = t
        solver.step(t)
        t += dt
    patch = circular_patch_mask(g, dx, d["patch_radius"], *d["patch_center"])
    np.savez_compressed(IN / "planar_T60.npz", act=act, D=D, patch=patch, dx=dx, radius_frac=d["patch_radius"])
    rec = json.loads((IN / "boundary.json").read_text())["inactive_vs_T"]
    rec = [r["inactive"] for r in rec if r["T"] == T][0]
    print(f"CHECK planar inactive cells at T=60: {int(np.isnan(act).sum())} recorded {rec}", flush=True)


def planar_residuals() -> None:
    from scripts import planar_table1 as pt
    from src.security.forgery import claimed_D_cfg, load_reference, spatial_residual_map, true_D_cfg
    if not (pt.ISCHEMIC_DIR / "voltage.npy").exists() or not (pt.HEALTHY_DIR / "voltage.npy").exists():
        for s in ("generate_ischemic_dataset.py", "generate_healthy_counterpart.py"):
            subprocess.run([sys.executable, str(ROOT / "scripts" / s)], check=True, cwd=ROOT)
    pt.CKPT_DIR = ROOT / "results/phase5/ckpt"
    pt.CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for tag in ("ischemic", "healthy"):   # the seed-0 twins of Table 1, saved by notebook1d06a2f0e9
        name = f"{tag}_seed0_steps6000.pt"
        shutil.copyfile(PACK / "ckpt" / name, pt.CKPT_DIR / name)
    ref_i = load_reference(pt.ISCHEMIC_DIR)
    ref_h = load_reference(pt.HEALTHY_DIR, metadata_source=pt.ISCHEMIC_DIR / "metadata.json")
    tw_i, tw_h = pt.fit_or_load(ref_i, "ischemic", 0, 6000), pt.fit_or_load(ref_h, "healthy", 0, 6000)
    seed0 = json.loads((IN / "seed0.json").read_text())
    D_true, D_adj = true_D_cfg(ref_i), claimed_D_cfg(ref_i, seed0["best_claimed_D"])
    out, d = {}, ref_i.diffusion
    for key, tw, D in (("reference", tw_i, D_true), ("fixed", tw_h, D_true), ("adjusted", tw_h, D_adj)):
        m = spatial_residual_map(tw, D, ref_i, pt.FRONT_WINDOW, device=pt.DEVICE)
        out[key] = m["residual_map"]
        out["K_" + key] = pt.ring_ratio(m, ref_i)[0]
        print(f"CHECK K_own {key}: {out['K_' + key]:.4f} recorded {seed0['K_own_' + key]:.4f}", flush=True)
    np.savez_compressed(IN / "planar_residuals.npz", x=m["x"], y=m["y"], cx=d["patch_center"][0] * ref_i.L,
                        cy=d["patch_center"][1] * ref_i.L, R=d["patch_radius"] * ref_i.L,
                        best_D=seed0["best_claimed_D"], **out)


def slow_solver() -> None:
    """Twin-style scoring of the solver fields at every b (no twins: --seeds 0)."""
    p = subprocess.run([sys.executable, str(ROOT / "scripts/atrium_slow_twins.py"), "--b", "0.05", "0.1", "0.2", "0.4",
                        "0.7", "1.0", "--seeds", "0", "--out", str(ROOT / "results/phase5/slow_solver")],
                       capture_output=True, text=True, cwd=ROOT)
    lines = [x for x in p.stdout.splitlines() if x.startswith("SOLVER ")]
    if not lines:
        raise RuntimeError(p.stdout[-2000:] + p.stderr[-4000:])
    new = json.loads(lines[0][7:])
    (IN / "slow_solver_all_b.json").write_text(json.dumps(new, indent=1))
    old = json.loads((IN / "slow_twins.json").read_text())["solver"]
    diff = max(abs(float(new[b][k]) - float(old[b][k])) for b in old for k in ("K_own", "remote_rms_pct", "amp"))
    print(f"CHECK solver scores vs stored ({list(old)}): max abs difference {diff:.5f}", flush=True)


if __name__ == "__main__":
    gather()
    planar_t60()
    planar_residuals()
    slow_solver()
    print("PREPARE DONE")
