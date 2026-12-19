"""Phase 4.6: the solver-level b = 0.4 case on ten patient atria. Design: results/phase4/design.md."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, ".")
from scripts.run_phase3_atria import D_ISCH, SCALE, simulate

cases, rows = [], []
for p in sorted(Path("data/processed/miccai_la").glob("*/sim_inputs.npz")):
    d = dict(np.load(p))
    if bool(d["scar_verified"]):
        cases.append((p.parent.name, d))
print("verified atria", len(cases), flush=True)
for case, d in cases[:10]:
    pts, faces, D = d["points_mm"], d["faces"].astype(np.int64), d["tensors"]
    tri, stim, heal = d["scar"].astype(bool), d["stim"].astype(bool), d["act_healthy"]
    scar = np.zeros(len(pts), bool)
    scar[np.unique(faces[tri])] = True
    remote = ~scar & (cKDTree(pts[scar]).query(pts)[0] >= 5.0)
    total = float(np.nanmax(heal))
    true = simulate(pts, faces, D, np.where(tri, D_ISCH, 1.0), stim)
    alt = simulate(pts, faces, D, np.where(tri, 0.4, 1.0), stim)
    row = {"case": case, "nodes": len(pts), "scar_nodes": int(scar.sum()), "remote_nodes": int(remote.sum()),
           "healthy_total": total, "inactive_scar_true": int((~np.isfinite(true))[scar].sum()),
           "inactive_scar_b04": int((~np.isfinite(alt))[scar].sum())}
    for name, act in (("b04", alt), ("b1", heal)):
        both = remote & np.isfinite(act) & np.isfinite(true)
        dt = act[both] - true[both]
        row["remote_rms_pct_" + name] = float(100 * np.sqrt(np.mean(dt ** 2)) / total)
        row["remote_rms_ms_" + name] = float(12.9 * np.sqrt(np.mean(dt ** 2)))
        row["remote_one_sided_" + name] = int((remote & (np.isfinite(act) != np.isfinite(true))).sum())
    rows.append(row)
    print("ATRIUM", json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
out = Path("results/phase4_atria")
out.mkdir(parents=True, exist_ok=True)
(out / "summary.json").write_text(json.dumps(rows, indent=1))
print("PHASE4.6 DONE", len(rows))
