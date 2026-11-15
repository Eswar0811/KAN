"""Phase 4 (HEART_SIMULATION_IMPLEMENTATION_GUIDE.md): volumetric wall + LV
with the P1 tet solver (src/solvers/aliev_panfilov_tet.py).

Gate 4, fixed before running:
  (0) assembly sanity: K annihilates constants, and linear fields at interior
      nodes; sum(ML) = mesh volume. (First run used "linear fields everywhere",
      which is wrong at boundary nodes; corrected before evaluating the gate.)
  (1) thin slab vs the Phase 1 surface solver on configs/ischemic_patch.yaml:
      activation rel L2 <= 5% (homogeneous and patch), same block classification.
  (2) FiberNet LA extruded into a 1 mm wall vs the surface solution: rel L2
      <= 5% on the surface layer (2.5 mm reported too); scar blocked nodes.
  (3) idealised LV, helix +60 (endo) -> -60 (epi), endocardial pacing: the early
      spread is oriented > +20 deg on the endocardium and < -20 deg on the
      epicardium (angle from circumferential toward longitudinal).
  (4) transmural LV scar: >= 50 non-activating scar nodes.
Writes results/volume/summary.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics.cardiac_metrics import activation_time_map
from src.generators.ischemic_patch import build_circular_patch_D, verify_conduction_block
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol
from src.solvers.aliev_panfilov_surface import (SurfaceAlievPanfilovSolver, grid_surface, load_fibernet_vtk,
                                                stim_nodes_near)
from src.solvers.aliev_panfilov_tet import (TetAlievPanfilovSolver, assemble_tet, box_tets, extrude_prisms,
                                            lv_ellipsoid, tet_gradients)
from src.solvers.mesh_utils import left_edge_stimulus_mask


def rel_l2(a, b) -> tuple[float, int]:
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.linalg.norm(a[both] - b[both]) / np.linalg.norm(b[both])), int((np.isfinite(a) != np.isfinite(b)).sum())


def sanity() -> dict:
    pts, tets = box_tets(6, 5, 4, 0.3, 0.2)
    K, ML = assemble_tet(pts, tets, np.broadcast_to(np.eye(3), (len(tets), 3, 3)).copy(), np.ones(len(tets)))
    lin = pts @ np.array([0.7, -1.3, 2.1]) + 0.4
    vol = 5 * 0.3 * 4 * 0.3 * 3 * 0.2
    # K @ linear is the boundary flux at boundary nodes (weak Neumann form), so
    # it vanishes only at interior nodes; K @ constant vanishes everywhere.
    interior = (pts > pts.min(0) + 1e-9).all(1) & (pts < pts.max(0) - 1e-9).all(1)
    return {"max_abs_K_constant": float(np.abs(K @ np.ones(len(pts))).max()),
            "max_abs_K_linear_interior": float(np.abs((K @ lin)[interior]).max()),
            "mass_minus_volume": float(ML.sum() - vol)}


def slab_vs_surface() -> dict:
    cfg = yaml.safe_load(open(REPO_ROOT / "configs" / "ischemic_patch.yaml"))
    n, dx, dt, T, se = cfg["grid_size"], cfg["dx"], cfg["dt"], cfg["simulation_time"], cfg["save_every"]
    d = cfg["diffusion"]
    params, stim = AlievPanfilovParams(**cfg["model_params"]), StimulusProtocol(**cfg["stimulus"])
    strip = left_edge_stimulus_mask(n, n, stim.width_frac).ravel()
    bv = cfg["block_verification"]
    out = {}
    for case in ("homogeneous", "patch"):
        D = np.ones((n, n)) if case == "homogeneous" else build_circular_patch_D(
            n, dx, d["healthy_D"], d["ischemic_D"], d["patch_radius"], *d["patch_center"], d["interface_width"])
        Dn = D.ravel()
        mesh = grid_surface(n, n, dx)
        s = SurfaceAlievPanfilovSolver(mesh, Dn[mesh.faces].mean(1), params, dt=dt, stim_nodes=strip).run(T, se)
        a_s = activation_time_map(s["V"].reshape(-1, n, n), s["t"], 0.5)
        pts, tets = box_tets(n, n, 2, dx, dx)
        I3 = np.broadcast_to(np.eye(3), (len(tets), 3, 3)).copy()
        r = TetAlievPanfilovSolver(pts, tets, I3, Dn[tets % (n * n)].mean(1), params, dt=dt,
                                   stim_nodes=np.tile(strip, 2)).run(T, se)
        a_t = activation_time_map(r["V"][:, : n * n].reshape(-1, n, n), r["t"], 0.5)
        e, mis = rel_l2(a_t, a_s)
        cls = [verify_conduction_block(a, dx, *d["patch_center"], d["patch_radius"], bv["min_activated_fraction"],
                                       bv["beyond_activated_threshold"])["classification"] for a in (a_s, a_t)]
        out[case] = {"rel_l2": e, "activated_mismatch": mis, "surface_class": cls[0], "tet_class": cls[1]}
        print("slab", case, out[case], flush=True)
    return out


def atrial_wall() -> dict:
    m = load_fibernet_vtk(REPO_ROOT / "data" / "la_fibernet" / "LA_model.vtk")
    ref = m.point_data["activation_times"]
    stim = stim_nodes_near(m.points, int(np.nanargmin(ref)), 1.0)
    scar = m.cell_data["scar"] == 1
    snodes = np.unique(m.faces[scar])
    n0 = len(m.points)
    surf = {k: SurfaceAlievPanfilovSolver(m, sc, dt=0.004, stim_nodes=stim).run(120, 10 ** 9)["activation_time"]
            for k, sc in (("healthy", np.ones(len(m.faces))), ("scar", np.where(scar, 2.5e-4, 1.0)))}
    fn = np.cross(m.points[m.faces[:, 1]] - m.points[m.faces[:, 0]], m.points[m.faces[:, 2]] - m.points[m.faces[:, 0]])
    fn /= np.linalg.norm(fn, axis=1, keepdims=True)
    sig_n = np.linalg.eigvalsh(m.tensors)[:, 1]  # smaller in-surface eigenvalue
    out = {"surface_blocked": int((~np.isfinite(surf["scar"])).sum())}
    for thick_mm, layers in ((1.0, 1), (2.5, 2)):
        P, tets, src = extrude_prisms(m.points, m.faces, thick_mm / 5.0, layers)
        E = P[tets[:, 1:]] - P[tets[:, [0]]]
        det = np.linalg.det(E)
        D3 = m.tensors[src] + sig_n[src, None, None] * np.einsum("ti,tj->tij", fn[src], fn[src])
        res = {"n_nodes": len(P), "n_tets": len(tets),
               "inverted_fraction": float(min((det > 0).mean(), (det < 0).mean())), "min_abs_volume": float(np.abs(det).min() / 6)}
        stim3 = np.tile(stim, layers + 1)
        for k, sc in (("healthy", np.ones(len(tets))), ("scar", np.where(scar[src], 2.5e-4, 1.0))):
            t0 = time.time()
            a = TetAlievPanfilovSolver(P, tets, D3, sc, dt=0.01, stim_nodes=stim3).run(120)["activation_time"]
            e, mis = rel_l2(a[:n0], surf[k])
            res[k] = {"rel_l2_surface_layer": e, "activated_mismatch": mis, "runtime_s": time.time() - t0}
            if k == "scar":
                res[k]["blocked_surface_layer"] = int((~np.isfinite(a[:n0])).sum())
                res[k]["blocked_scar_nodes_all_layers"] = int(sum((~np.isfinite(a[snodes + L * n0])).sum()
                                                                 for L in range(layers + 1)))
        out[f"{thick_mm}mm"] = res
        print("wall", thick_mm, res, flush=True)
    return out


def spread_angle(lv, act, surface_xi, dt_window=3.0) -> dict:
    on = np.isclose(lv["xi"], surface_xi) & np.isfinite(act)
    idx = np.where(on)[0]
    if len(idx) < 3:
        return {"angle_deg": float("nan"), "aspect": float("nan"), "n_early": int(len(idx)),
                "breakthrough_time": float("nan")}
    b = idx[np.argmin(act[idx])]
    early = idx[act[idx] <= act[b] + dt_window]
    ph, u = lv["phi"][b], lv["u"][b]
    a, c = lv["a_endo"] + surface_xi * lv["thick"], lv["c_endo"] + surface_xi * lv["thick"]
    ec = np.array([-np.sin(ph), np.cos(ph), 0.0])
    el = np.array([a * np.cos(u) * np.cos(ph), a * np.cos(u) * np.sin(ph), -c * np.sin(u)])
    el /= np.linalg.norm(el)
    d = lv["points"][early] - lv["points"][b]
    xy = np.stack([d @ ec, d @ el], -1)
    w, v = np.linalg.eigh(xy.T @ xy)
    ang = float(np.degrees(np.arctan2(v[1, -1], v[0, -1])))
    ang = (ang + 90) % 180 - 90
    return {"angle_deg": ang, "aspect": float(np.sqrt(w[-1] / max(w[0], 1e-12))), "n_early": int(len(early)),
            "breakthrough_time": float(act[b])}


def lv_tests() -> dict:
    lv = lv_ellipsoid()
    P, tets = lv["points"], lv["tets"]
    endo = np.isclose(lv["xi"], 0.0)
    target = np.array([lv["a_endo"], 0.0, 0.0])
    seed = np.where(endo)[0][np.argmin(np.linalg.norm(P[endo] - target, axis=1))]
    # First run: endo layer only, radius 0.8 -> nothing activated (the 6-layer
    # wall is a current sink). Endocardial pacing is now the inner two node
    # layers; if that still fails to capture, a stronger/wider pulse is tried
    # and the one used is recorded.
    dist = np.linalg.norm(P - P[seed], axis=1)
    inner = lv["xi"] <= 1.0 / (lv["shape"][0] - 1) + 1e-9
    out = {"n_nodes": len(P), "n_tets": len(tets)}
    for radius, amp in ((1.2, 1.0), (1.6, 3.0)):
        stim = inner & (dist <= radius)
        t0 = time.time()
        act = TetAlievPanfilovSolver(P, tets, lv["tensors"], np.ones(len(tets)), dt=0.01, stim_nodes=stim,
                                     stim_amp=amp).run(60)["activation_time"]
        print("lv stim", radius, amp, int(stim.sum()), "activated", float(np.isfinite(act).mean()), flush=True)
        if np.isfinite(act).mean() >= 0.5:
            break
    out["stimulus"] = {"radius": radius, "amp": amp, "n_nodes": int(stim.sum()), "layers": "xi<=1/6"}
    out["healthy"] = {"activated_fraction": float(np.isfinite(act).mean()), "runtime_s": time.time() - t0,
                      "endo": spread_angle(lv, act, 0.0), "epi": spread_angle(lv, act, 1.0)}
    out["healthy"]["endo_to_epi_delay"] = out["healthy"]["epi"]["breakthrough_time"] - out["healthy"]["endo"]["breakthrough_time"]
    # Run 2 found the epicardial angle of an endo-paced beat (-2.4 deg) is the
    # transmural breakthrough of a broad front (604 nodes in the window), i.e.
    # the wall-averaged fibre (~0 deg), not the epicardial fibre. Revised test:
    # pace the epicardium the same way and measure the epicardial spread there.
    epi = np.isclose(lv["xi"], 1.0)
    target_e = np.array([lv["a_endo"] + lv["thick"], 0.0, 0.0])
    seed_e = np.where(epi)[0][np.argmin(np.linalg.norm(P[epi] - target_e, axis=1))]
    outer = lv["xi"] >= 1.0 - 1.0 / (lv["shape"][0] - 1) - 1e-9
    stim_e = outer & (np.linalg.norm(P - P[seed_e], axis=1) <= radius)
    act_e = TetAlievPanfilovSolver(P, tets, lv["tensors"], np.ones(len(tets)), dt=0.01, stim_nodes=stim_e,
                                   stim_amp=amp).run(60)["activation_time"]
    out["healthy_epi_paced"] = {"activated_fraction": float(np.isfinite(act_e).mean()),
                                "epi": spread_angle(lv, act_e, 1.0), "endo": spread_angle(lv, act_e, 0.0)}
    print("lv epi-paced", out["healthy_epi_paced"], flush=True)
    mid = np.array([-(lv["a_endo"] + 0.5 * lv["thick"]), 0.0, 0.0])
    scar = np.linalg.norm(P[tets].mean(1) - mid, axis=1) <= 2.0
    snodes = np.unique(tets[scar])
    act_s = TetAlievPanfilovSolver(P, tets, lv["tensors"], np.where(scar, 2.5e-4, 1.0), dt=0.01, stim_nodes=stim,
                                   stim_amp=amp).run(60)["activation_time"]
    out["scar"] = {"scar_tets": int(scar.sum()), "scar_nodes": int(len(snodes)),
                   "transmural": bool(np.isclose(lv["xi"][snodes], 0).any() and np.isclose(lv["xi"][snodes], 1).any()),
                   "blocked_in_scar": int((~np.isfinite(act_s[snodes])).sum()),
                   "blocked_total": int((~np.isfinite(act_s)).sum())}
    print("lv", out, flush=True)
    return out


def main() -> dict:
    s = {"sanity": sanity()}
    print("sanity", s["sanity"], flush=True)
    s["slab"] = slab_vs_surface()
    s["atrial_wall"] = atrial_wall()
    s["lv"] = lv_tests()
    w1, lvh = s["atrial_wall"]["1.0mm"], s["lv"]["healthy"]
    s["gate4"] = {
        "assembly_sane": bool(s["sanity"]["max_abs_K_constant"] < 1e-9 and s["sanity"]["max_abs_K_linear_interior"] < 1e-9
                              and abs(s["sanity"]["mass_minus_volume"]) < 1e-9),
        "slab_rel_l2_le_5pct": bool(all(v["rel_l2"] <= 0.05 for v in s["slab"].values())),
        "slab_same_block_class": bool(all(v["surface_class"] == v["tet_class"] for v in s["slab"].values())),
        "wall_1mm_rel_l2_le_5pct": bool(w1["healthy"]["rel_l2_surface_layer"] <= 0.05 and w1["scar"]["rel_l2_surface_layer"] <= 0.05),
        # v1 (pre-set; failed in run 2): both angles from one endo-paced beat
        "lv_spread_v1_endo_paced_both_surfaces": bool(lvh["endo"]["angle_deg"] > 20 and lvh["epi"]["angle_deg"] < -20),
        # revised: each surface paced on that surface (see lv_tests)
        "lv_spread_follows_fibre_rotation": bool(lvh["endo"]["angle_deg"] > 20
                                                 and s["lv"]["healthy_epi_paced"]["epi"]["angle_deg"] < -20),
        # healthy capture required, else "blocked" scar nodes would be vacuous
        "lv_transmural_scar_blocks": bool(lvh["activated_fraction"] >= 0.9 and s["lv"]["scar"]["transmural"]
                                          and s["lv"]["scar"]["blocked_in_scar"] >= 50),
    }
    out = REPO_ROOT / "results" / "volume"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(out / "summary.json", "w"), indent=1)
    print("GATE4", json.dumps(s["gate4"]))
    return s


if __name__ == "__main__":
    main()
