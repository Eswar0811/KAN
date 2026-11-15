"""Phase 1, Step 1.3: run the healthy and true (scar) scenarios on the FiberNet
left atrium with the P1 surface solver and write
results/la_surface/{fields.npz, summary.json, report.md}.

Usage:
    python scripts/run_la_surface.py                     # configs/la_surface.yaml
    python scripts/run_la_surface.py configs/other.yaml
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.solvers.aliev_panfilov_fd import AlievPanfilovParams
from src.solvers.aliev_panfilov_surface import (
    SURFACE_SOLVER_VERSION,
    SurfaceAlievPanfilovSolver,
    load_fibernet_vtk,
    stim_nodes_near,
)

DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "la_surface.yaml"


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def sig3(x: float) -> float:
    return float(f"{x:.3g}")


def run_scenario(mesh, scale, stim, cfg) -> dict:
    solver = SurfaceAlievPanfilovSolver(
        mesh, scale, AlievPanfilovParams(**cfg["model_params"]), dt=cfg["dt"], stim_nodes=stim,
        stim_amp=cfg["stim_amplitude"], stim_t=tuple(cfg["stim_t"]),
        activation_threshold=cfg["activation_threshold"],
    )
    t0 = time.time()
    res = solver.run(cfg["T"], save_every=cfg["save_every"])
    res["runtime_s"] = time.time() - t0
    return res


def main(config_path: Path = DEFAULT_CONFIG_PATH) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if not (REPO_ROOT / cfg["mesh_path"]).exists():
        print(f"not found: {cfg['mesh_path']} (download github.com/fsahli/FiberNet data/LA_model.vtk) -- skipping")
        return {}
    reading = cfg.get("tensor_reading", "guide")
    mesh = load_fibernet_vtk(REPO_ROOT / cfg["mesh_path"], cfg["scale_mm_per_unit"], cfg["fibre_normalisation"],
                             reading=reading)
    ref_h = mesh.point_data["activation_times"]
    ref_s = mesh.point_data["activation_times_scar"]
    scar_tri = mesh.cell_data["scar"] == 1
    scar_nodes = np.zeros(len(mesh.points), dtype=bool)
    scar_nodes[np.unique(mesh.faces[scar_tri])] = True

    assert cfg["pacing"] == "earliest_activation", f"unsupported pacing {cfg['pacing']!r}"
    pace_idx = int(np.nanargmin(ref_h))
    stim = stim_nodes_near(mesh.points, pace_idx, cfg["stim_radius"])

    healthy_scale = np.ones(len(mesh.faces))
    true_scale = np.where(scar_tri, cfg["D_isch"], 1.0)
    print(f"mesh: {len(mesh.points)} nodes, {len(mesh.faces)} triangles, mean edge {mesh.mean_edge:.3f} units; "
          f"scar: {scar_tri.sum()} triangles / {scar_nodes.sum()} nodes; stim: {stim.sum()} nodes")

    healthy = run_scenario(mesh, healthy_scale, stim, cfg)
    true = run_scenario(mesh, true_scale, stim, cfg)
    act_h, act_t = healthy["activation_time"], true["activation_time"]

    blocked = ~np.isfinite(act_t)
    n_blocked = int(blocked.sum())
    n_blocked_in_scar = int((blocked & scar_nodes).sum())
    assert np.isfinite(act_h).mean() > 0.99, "healthy run failed to activate the atrium"

    r_h = pearson(act_h, ref_h)
    r_s = pearson(act_t, ref_s)
    proto = cfg["prototype_reference"]
    summary = {
        "surface_solver_version": SURFACE_SOLVER_VERSION,
        "mesh": {"n_nodes": len(mesh.points), "n_triangles": len(mesh.faces), "mean_edge_units": mesh.mean_edge,
                 "scar_triangles": int(scar_tri.sum()), "scar_nodes": int(scar_nodes.sum())},
        "pacing": {"node": pace_idx, "n_stim_nodes": int(stim.sum())},
        "dt": cfg["dt"], "T": cfg["T"], "stability_bound": healthy["stability_bound"],
        "healthy": {"pearson_r_vs_dataset": r_h, "total_activation_time": float(np.nanmax(act_h)),
                    "activated_fraction": float(np.isfinite(act_h).mean()), "runtime_s": healthy["runtime_s"]},
        "true_scar": {"pearson_r_vs_dataset_scar": r_s, "blocked_nodes": n_blocked,
                      "blocked_nodes_in_scar": n_blocked_in_scar,
                      "total_activation_time": float(np.nanmax(act_t)), "runtime_s": true["runtime_s"]},
        "tensor_reading": reading,
        "prototype_reference": proto,
        # The prototype used the guide reading, so r is compared only under it.
        "healthy_r_matches_prototype_3sf": bool(sig3(r_h) == sig3(proto["healthy_pearson_r"])) if reading == "guide" else None,
        "gate": {
            "healthy_r_ge_0p95": bool(r_h >= 0.95),
            "blocked_nodes_match_prototype_3sf": bool(sig3(n_blocked) == sig3(proto["scar_blocked_nodes"])),
            "blocked_set_nonempty": bool(n_blocked > 0),
        },
    }

    out = REPO_ROOT / cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "fields.npz", points=mesh.points, faces=mesh.faces, scar_tri=scar_tri, stim=stim,
        t=healthy["t"], V_healthy=healthy["V"], V_true=true["V"],
        act_healthy=act_h, act_true=act_t, ref_healthy=ref_h, ref_scar=ref_s,
    )
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    g = summary["gate"]
    lines = [
        "# Phase 1: FiberNet LA surface simulation", "",
        f"Tensor reading: `{reading}`. Mesh: {len(mesh.points)} nodes, {len(mesh.faces)} triangles, mean edge {mesh.mean_edge:.3f} units "
        f"(x{cfg['scale_mm_per_unit']} mm). dt = {cfg['dt']} (stability bound {healthy['stability_bound']:.4g}), T = {cfg['T']}.", "",
        "| Quantity | This run | Prototype |", "|---|---|---|",
        f"| Healthy Pearson r vs dataset `activation_times` | {r_h:.4f} | {proto['healthy_pearson_r']} |",
        f"| Scar: blocked nodes (never activate) | {n_blocked} | {proto['scar_blocked_nodes']} |",
        f"| Scar: blocked nodes inside scar | {n_blocked_in_scar} | n/a |",
        f"| Scar Pearson r vs dataset `activation_times_scar` | {r_s:.4f} | n/a |",
        f"| Healthy total activation time | {np.nanmax(act_h):.2f} | n/a |", "",
        "## Gate", "",
        *[f"- {k}: **{'PASS' if v else 'FAIL'}**" for k, v in g.items()], "",
        "The la_sim.py prototype is not in the repository, so the 3-s.f. comparison is against its "
        "published numbers (guide Section 0.2), not a diff of its summary.json.",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CONFIG_PATH)
