"""Prediction accuracy of the planar twins (MAE, RMSE, R^2, relative L2).

Refits the reference (ischaemic) and healthy-counterpart twins with the
paper's settings (fit_field_twin: 4x128 tanh MLP, 6000 Adam steps, batch
4096, lr 1e-3, step decay 0.3 every 2500 steps) for seeds 0..7, and scores
each twin's (V, W) prediction against its finite-difference reference on the
full 128x128 grid at all 301 saved frames.

Usage: python scripts/twin_prediction_metrics.py [n_seeds]
"""
from __future__ import annotations
import os, sys, json, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from src.security.forgery import fit_field_twin, load_reference

ISCH = REPO / "data/ischemic_reference/sample_001"
HEAL = REPO / "data/ischemic_reference/healthy_counterpart"
OUT = REPO / "results/twin_prediction_metrics"; OUT.mkdir(parents=True, exist_ok=True)
PACING = 1.0

@torch.no_grad()
def predict(twin, ref):
    nt = ref.V.shape[0]; g = (np.arange(ref.grid_size) * ref.dx).astype(np.float32)
    X, Y = np.meshgrid(g, g); x = torch.as_tensor(X.ravel()).view(-1, 1); y = torch.as_tensor(Y.ravel()).view(-1, 1)
    V = np.empty_like(ref.V, dtype=np.float32); W = np.empty_like(ref.W, dtype=np.float32)
    for k in range(nt):
        t = torch.full_like(x, float(ref.t[k])); p = torch.full_like(x, PACING)
        o = twin(x, y, t, p).numpy()
        V[k] = o[:, 0].reshape(ref.grid_size, ref.grid_size); W[k] = o[:, 1].reshape(ref.grid_size, ref.grid_size)
    return V, W

def scores(pred, true):
    e = pred - true
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e**2).mean())),
                R2=float(1 - (e**2).sum() / ((true - true.mean())**2).sum()),
                relL2=float(np.linalg.norm(e) / np.linalg.norm(true)))

def main(n_seeds=8):
    refs = {"reference_ischaemic": load_reference(ISCH),
            "healthy_counterpart": load_reference(HEAL, metadata_source=ISCH / "metadata.json")}
    rows = []
    for seed in range(n_seeds):
        for name, ref in refs.items():
            t0 = time.time()
            twin, rep = fit_field_twin(ref, PACING, steps=6000, seed=seed)
            V, W = predict(twin, ref)
            r = dict(seed=seed, twin=name, params=sum(p.numel() for p in twin.parameters()),
                     final_data_loss=rep.final_data_loss, fit_seconds=time.time() - t0,
                     V=scores(V, ref.V), W=scores(W, ref.W))
            rows.append(r); print(json.dumps(r), flush=True)
            json.dump(rows, open(OUT / "per_seed.json", "w"), indent=1)
    summ = {}
    for name in refs:
        sub = [r for r in rows if r["twin"] == name]
        summ[name] = {}
        for var in ("V", "W"):
            summ[name][var] = {}
            for m in ("MAE", "RMSE", "R2", "relL2"):
                a = np.array([r[var][m] for r in sub]); n = len(a)
                from scipy import stats
                h = stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
                summ[name][var][m] = dict(mean=float(a.mean()), lo=float(a.mean() - h), hi=float(a.mean() + h), n=n)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
