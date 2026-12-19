"""Phase 4.4: the slow-conduction solver family for other scar sizes and places. Design: results/phase4/design.md."""
import json
import os
import subprocess
import sys
from pathlib import Path

import meshio
import numpy as np

R = Path(os.environ.get("KAN_REPO") or Path(__file__).resolve().parents[1])
sys.path.insert(0, str(R))
from src.data.la_atlas import geodesic_from  # noqa: E402

m = meshio.read(R / "data/la_fibernet/LA_model.vtk")
P, F = m.points.astype(float), m.cells_dict["triangle"].astype(np.int64)
scar = m.cell_data["scar"][0].astype(bool)
pace = P[int(np.argmin(m.point_data["activation_times"]))]
area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
r0 = float(np.sqrt(area[scar].sum() / np.pi))
sites = [int(np.linalg.norm(P - P[F[scar]].mean((0, 1)), axis=1).argmin())]
for _ in range(2):
    d = np.min([np.linalg.norm(P - P[i], axis=1) for i in sites] + [np.linalg.norm(P - pace, axis=1)], axis=0)
    sites.append(int(d.argmax()))
cases = {"original": scar}
for i, c in enumerate(sites):
    g = geodesic_from(P, F, c, limit=2.0 * r0)
    for f in (0.6, 1.0, 1.4):
        cases[f"L{i + 1}_r{f}"] = (g[F] <= f * r0).all(1)
print("original radius mm", round(r0, 2), "sites", sites, flush=True)

src = (R / "scripts/atrium_slow_conduction.py").read_text()
old = 'scar = m.cell_data["scar"][0].astype(bool)'
assert src.count(old) == 1
(R / "scripts/_slow_case.py").write_text(src.replace(old, 'scar = np.load(os.environ["LA_SCAR"])'))
out = R / "results/phase4_scar"
out.mkdir(parents=True, exist_ok=True)
rows = {}
for name, mask in cases.items():
    np.save(out / f"{name}.npy", mask)
    env = dict(os.environ, KAN_REPO=str(R), LA_SCAR=str(out / f"{name}.npy"), LA_SLOW_OUT=str(out / name))
    p = subprocess.run([sys.executable, "scripts/_slow_case.py"], cwd=R, env=env, capture_output=True, text=True)
    if p.returncode:
        print("CASE", name, "FAILED", p.stderr[-800:], flush=True)
        continue
    s = json.loads((out / name / "summary.json").read_text())
    rows[name] = dict(s, radius_mm=round(float(np.sqrt(area[mask].sum() / np.pi)), 2), triangles=int(mask.sum()))
    t = s["true_scar"]
    print("CASE", name, "radius", rows[name]["radius_mm"], "scar_nodes", s["n_scar_nodes"], "true_inactive",
          t["inactive_scar_nodes"], "true_K", round(t["K_own"], 2), flush=True)
    for r in s["family"]:
        print("ROW", name, r["b"], "inactive", r["inactive_scar_nodes"], "K", round(r["K_own"], 2), "remote",
              round(r["remote_AT_rms_pct_of_healthy_total"], 3), "amp", round(r["egm_amplitude_score_abs_ln"], 3),
              "slope", round(r["egm_downslope_score_abs_ln"], 3), flush=True)
(out / "all_cases.json").write_text(json.dumps(rows, indent=1))
print("PHASE4.4 DONE", len(rows), "of", len(cases))
