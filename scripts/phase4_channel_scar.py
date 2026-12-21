"""Phase 4.5: scar with a narrow conducting channel. Design: results/phase4/design_45.md (fixed before the run).

Runs scripts/atrium_slow_conduction.py with one source line changed: the true conductivity is where(scar & ~channel, D*, 1.0).
Everything else (state, residuals, remote set, electrogram, the b-family over the whole scar region) is unchanged.
Cases: none (reproduction check), and channel widths 2, 4, 6 mm in two orientations (aligned with the pacing-site-to-scar direction, across it).

Usage (Kaggle, CPU):  python scripts/phase4_channel_scar.py [--quick] [--workers 3]
Writes results/phase4_channel/{<case>/summary.json, all_cases.json, readout.md}
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import meshio
import numpy as np

R = Path(os.environ.get("KAN_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(R))
WIDTHS = (2, 4, 6)
OUT = R / "results/phase4_channel"


def masks():
    m = meshio.read(R / "data/la_fibernet/LA_model.vtk")
    P, F = m.points.astype(float), m.cells_dict["triangle"].astype(np.int64)
    scar = m.cell_data["scar"][0].astype(bool)
    pace = P[int(np.argmin(m.point_data["activation_times"]))]
    cen = P[F].mean(1)
    nrm = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    area = 0.5 * np.linalg.norm(nrm, axis=1)
    c0 = cen[scar].mean(0)
    n = nrm[scar].sum(0); n /= np.linalg.norm(n)
    d = c0 - pace; d -= d.dot(n) * n; d /= np.linalg.norm(d)
    a = np.cross(n, d)
    out = {"none": np.zeros(len(F), bool)}
    for name, v in (("aligned", d), ("across", a)):
        r = cen - c0
        dist = np.linalg.norm(r - (r @ v)[:, None] * v, axis=1)
        for w in WIDTHS:
            out[f"{name}_w{w}"] = scar & (dist <= w / 2)
    info = {k: {"channel_triangles": int(v.sum()), "share_of_scar_area": float(area[v].sum() / area[scar].sum())} for k, v in out.items()}
    return out, info, int(scar.sum())


def run_case(name, mask, quick):
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{name}_channel.npy", mask)
    env = dict(os.environ, KAN_REPO=str(R), LA_CHANNEL=str(OUT / f"{name}_channel.npy"), LA_SLOW_OUT=str(OUT / name),
               OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "scripts/_slow_channel.py"] + (["--quick"] if quick else [])
    p = subprocess.run(cmd, cwd=R, env=env, capture_output=True, text=True)
    if p.returncode:
        print("CASE", name, "FAILED", p.stderr[-1200:], flush=True)
        return name, None
    s = json.loads((OUT / name / ("summary_quick.json" if quick else "summary.json")).read_text())
    t = s["true_scar"]
    print("CASE", name, "channel_tris", int(mask.sum()), "true_inactive_scar_nodes", t["inactive_scar_nodes"], "true_K", round(t["K_own"], 2), flush=True)
    for r in s["family"]:
        print("ROW", name, r["b"], "inactive", r["inactive_scar_nodes"], "K", round(r["K_own"], 2), "remote%", round(r["remote_AT_rms_pct_of_healthy_total"], 3),
              "amp", round(r["egm_amplitude_score_abs_ln"], 3), "slope", round(r["egm_downslope_score_abs_ln"], 3), flush=True)
    return name, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    src = (R / "scripts/atrium_slow_conduction.py").read_text()
    old = "s_true = np.where(scar, D_STAR, 1.0)"
    assert src.count(old) == 1
    (R / "scripts/_slow_channel.py").write_text(src.replace(old, 's_true = np.where(scar & ~np.load(os.environ["LA_CHANNEL"]), D_STAR, 1.0)'))
    M, info, n_scar_tri = masks()
    print("scar triangles", n_scar_tri, json.dumps(info), flush=True)
    todo = {"aligned_w4": M["aligned_w4"]} if a.quick else M
    with ThreadPoolExecutor(a.workers) as ex:
        res = dict(ex.map(lambda kv: run_case(kv[0], kv[1], a.quick), todo.items()))
    rows = {k: dict(v, channel=info[k]) for k, v in res.items() if v}
    (OUT / ("all_cases_quick.json" if a.quick else "all_cases.json")).write_text(json.dumps({"scar_triangles": n_scar_tri, "cases": rows}, indent=1))
    md = ["# Phase 4.5 channel scar", "", "Remote RMS difference (% of healthy total) between the true tissue with the channel and the alternative reporting the whole scar at b x healthy.", "",
          "| case | channel share of scar | true inactive scar nodes | true K_own | b=0.05 | 0.1 | 0.2 | 0.4 | 0.7 | 1.0 | min over b |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, s in rows.items():
        rem = {r["b"]: r["remote_AT_rms_pct_of_healthy_total"] for r in s["family"]}
        md.append(f"| {k} | {100 * s['channel']['share_of_scar_area']:.0f}% | {s['true_scar']['inactive_scar_nodes']} | {s['true_scar']['K_own']:.2f} | " +
                  " | ".join(f"{rem[b]:.3f}" if b in rem else "" for b in (0.05, 0.1, 0.2, 0.4, 0.7, 1.0)) + f" | {min(rem.values()):.3f} |")
    (OUT / ("readout_quick.md" if a.quick else "readout.md")).write_text("\n".join(md) + "\n")
    print("PHASE4.5 DONE", len(rows), "of", len(todo))
