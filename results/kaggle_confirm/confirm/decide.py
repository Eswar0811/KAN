"""From electrograms to an answer: block, conducting or undecided. Thresholds come from the development conditions only."""
import numpy as np, torch
from confirm import plan as PL
from confirm.bank import GRID, BANKS
DEV = "cuda" if torch.cuda.is_available() else "cpu"; LAGS = np.arange(-int(PL.RULE["lag_ms"] / 1.29), int(PL.RULE["lag_ms"] / 1.29) + 1, 2)
load = lambda tag, name: dict(np.load(BANKS / f"{tag}__{name}.npz"))

class Twin:
    """Predictions of the twin library (block and slow scars; one or several cell settings) at the claimed sites."""
    def __init__(s, tag, library):
        s.tag = tag; L = [load(tag, v["name"]) for v in (PL.FIBER if tag == "fibernet" else PL.PATIENT) if v["role"] == "library"]
        if library == "single": L = L[:1]
        z = L[0]; nb = 1 + len(PL.B_DESIGN); S, n4 = len(z["sites"]), 4; s.S = S; s.far = np.flatnonzero(z["far"])
        a = z["act"][z["sites"], 1:nb]; a = np.where(np.isfinite(a), a, np.nan); lo = np.nanmin(a, 1) - PL.RULE["window_ms"][0]; hi = np.nanmax(a, 1) + PL.RULE["window_ms"][1]
        s.mask = ((GRID[None] >= lo[:, None]) & (GRID[None] <= hi[:, None])).astype(np.float32)       # window from the twin alone
        s.centre = np.nanmean(a, 1); s.refs = z["refs"]
        E = np.stack([q["egm"][:nb, : S * n4].reshape(nb, S, n4, -1)[:, :, 0] for q in L])            # (library, b, site, time)
        T = np.stack([np.roll(E, l, -1) for l in LAGS], 3); w = s.mask[None, None, :, None]           # (lib, b, site, lag, time)
        T = (T - (T * w).sum(-1, keepdims=True) / w.sum(-1, keepdims=True)) * w; T /= np.linalg.norm(T, axis=-1, keepdims=True) + 1e-12
        s.T = torch.as_tensor(T, device=DEV, dtype=torch.float32)
        blk = s.T[0, 0, :, len(LAGS) // 2]                                                            # twin's own prediction, before any recording:
        c = torch.einsum("st,bslt->bsl", blk, s.T[0, 1:][torch.as_tensor([b >= PL.B_NEAR for b in PL.B_DESIGN], device=DEV)]).clamp(min=0).amax(-1)
        s.separation = (1 - c ** 2).amin(0).cpu().numpy()                                             # how differently would block and slow scar look here?
        s.good = np.flatnonzero(s.separation >= PL.RULE["min_predicted_separation"]); s.testable = len(s.good) >= PL.RULE["min_sites"]
        s.ref = [np.median(np.ptp(q["egm"][0, S * n4:], axis=-1)) for q in L]
        g = np.random.default_rng(1); s.lnamp = np.zeros(E.shape[:3])                                  # expected log amplitude WITH 10 % noise, so noise does not bias the test
        for _ in range(40):
            q = E + 0.1 * np.ptp(E, axis=-1, keepdims=True) * g.standard_normal(E.shape).astype(np.float32)
            s.lnamp += np.log(np.ptp(np.where(s.mask > 0, q, q.mean(-1, keepdims=True)), axis=-1) / np.array(s.ref)[:, None, None]) / 40
        s.act = np.stack([q["act"][:, :nb] for q in L])                                               # (lib, node, b)

    def align(s, X, act, rng):
        """Put the recordings on the twin's clock: offset and speed ratio fitted on 20 remote activation times (2.2 ms error)."""
        a = s.act[0, s.refs, 0]; ok = np.isfinite(act[s.refs]) & np.isfinite(a); y = act[s.refs][ok] + PL.RULE["timing_sd_ms"] * rng.standard_normal(ok.sum())
        k, c = np.polyfit(a[ok], y, 1); d = np.rint(((k - 1) * s.centre + c) / 1.29).astype(int)                     # shift per site, in samples; no stretching
        i = np.clip(np.arange(X.shape[-1])[None] + d[:, None], 0, X.shape[-1] - 1); return np.take_along_axis(X, np.broadcast_to(i[None], X.shape), 2)

    def evidence(s, X, rms, refamp, rng, probes):
        """X: (repeat, site, time) noisy recordings, rms: their noise level (read off a quiet stretch in practice). Positive evidence = better explained by block than by any slow scar."""
        R = len(X); anywhere = np.argsort(rng.random((R, s.S)), 1)[:, : max(probes)]
        chosen = s.good[np.argsort(rng.random((R, len(s.good))), 1)[:, : max(probes)]] if s.testable else None      # random among the sites the twin calls informative
        x = torch.as_tensor(X, device=DEV, dtype=torch.float32); w = torch.as_tensor(s.mask, device=DEV)
        x = (x - (x * w).sum(-1, keepdim=True) / w.sum(-1, keepdim=True)) * w; nx = x.norm(dim=-1, keepdim=True) + 1e-12; x = x / nx
        nu = (torch.as_tensor(rms, device=DEV, dtype=torch.float32) ** 2 * w.sum(-1) / nx[..., 0] ** 2).clamp(max=.9)        # share of the energy that is noise
        V, B = s.T.shape[:2]; c = torch.einsum("vbslt,rst->rvbsl", s.T, x).clamp(min=0).amax(-1); e = (1 - c ** 2 / (1 - nu[:, None, None])).cpu().numpy()
        la = np.log(np.ptp(np.where(s.mask[None] > 0, X, X.mean(-1, keepdims=True)), axis=-1) / refamp); q = (la[:, None, None] - s.lnamp[None]) ** 2
        out = {}
        for nm, d0, perm in (("shape", e, chosen), ("shape, any site", e, anywhere), ("amplitude", q, chosen)):
            if perm is None: continue
            d = np.take_along_axis(d0, perm[:, None, None], 3)
            for m in probes:
                z = d[..., :m].mean(-1); blk, slow = z[:, :, 0].min(1), z[:, :, 1:].min((1, 2))        # best library member for each answer
                out[nm, m] = (slow - blk, np.minimum(slow, blk))
        return out

    def timing(s, act, rng, probes, R):
        """Remote activation times with 2.2 ms error, after fitting an unknown clock offset and scale."""
        out = {}; ok = s.far[np.isfinite(act[s.far]) & np.isfinite(s.act[:, s.far]).all((0, 2))]
        for m in probes:
            ev = np.zeros((R, 2))
            for r in range(R):
                i = rng.choice(ok, min(m, len(ok)), False); y = act[i] + PL.RULE["timing_sd_ms"] * rng.standard_normal(len(i)); y = y - y.mean()
                A = s.act[:, i]; A = A - A.mean(1, keepdims=True); g = np.einsum("vib,i->vb", A, y); rss = (y ** 2).sum() - g ** 2 / (A ** 2).sum(1)
                rss = rss / (len(i) * PL.RULE["timing_sd_ms"] ** 2); ev[r] = rss[:, 1:].min() - rss[:, 0].min(), rss.min()
            out["timing", m] = (ev[:, 0], ev[:, 1])
        return out

def noisy(z, j, S, kind, rng, R, bank):
    """R recordings per site: a random position within 3 mm of the claimed one, plus white or measured (ARGO) noise."""
    E = z["egm"][j, : S * 4].reshape(S, 4, -1); X = E[np.arange(S)[None], rng.integers(0, 4, (R, S))]; p = np.ptp(X, axis=-1, keepdims=True)
    if kind.startswith("white"): sd = float(kind[5:]) / 100 * p; return X + sd * rng.standard_normal(X.shape).astype(np.float32), sd[..., 0]
    i = rng.integers(0, len(bank["noise"]), (R, S)); g = bank["noise"][i][:, :, : X.shape[-1]] * p; return X + g, g.std(-1)            # noise already in units of the beat's peak-to-peak

def thresholds(rows, alpha):
    """rows: [(is_block, evidence, misfit)] of the development conditions."""
    hi = max(np.quantile(e, 1 - alpha) for b, e, _ in rows if not b); lo = min(np.quantile(e, alpha) for b, e, _ in rows if b)
    lo, hi = min(lo, hi), max(lo, hi)                               # an answer needs evidence as strong as the development runs gave; in between: undecided
    return dict(block_above=float(hi), conducting_below=float(lo), misfit_max=float(max(np.quantile(f, .99) for *_, f in rows)))

def answer(e, f, th):
    a = np.where(e > th["block_above"], 1, np.where(e < th["conducting_below"], -1, 0)); return np.where(f > th["misfit_max"], 0, a)
