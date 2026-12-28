"""Measured electrograms (ARGO, PhysioNet): real noise for the test, and how much real waveforms vary. Usage: python -m confirm.argo DATA_DIR"""
import json, os, re, sys
from pathlib import Path
import numpy as np, wfdb
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial import cKDTree
OUT = Path(os.environ["REV_OUT"]); QUICK = os.environ.get("REV_QUICK", "0") == "1"
root = Path(sys.argv[1]); heads = sorted(root.rglob("*.hea")); assert heads, f"no WFDB records under {root}"
ECG = re.compile(r"^(ECG[_ -]?)?(I|II|III|AVR|AVL|AVF|V[1-6])$", re.I); DT, NT = 1.29, 280
hp = butter(2, 16, "highpass", fs=1000, output="sos")
def channels(rec):
    """12 surface leads by name, the bipolar channel as the one closest to the difference of the other two, and the unipolar pair."""
    nm = [s.strip() for s in rec.sig_name]; e = [i for i, s in enumerate(nm) if ECG.match(s)]; r = [i for i in range(len(nm)) if i not in e]
    if len(r) != 3: return None
    x = np.nan_to_num(sosfiltfilt(hp, np.nan_to_num(rec.p_signal[:, r]), axis=0))
    cc = lambda a, b: abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    sc = [cc(x[:, i], x[:, (i + 1) % 3] - x[:, (i + 2) % 3]) for i in range(3)]; b = next((i for i in range(3) if re.search("bip|-", nm[r[i]], re.I)), int(np.argmax(sc)))   # a hyphen (20A_9-10) marks the bipolar channel
    return e, r[b], [r[i] for i in range(3) if i != b], nm, float(sc[b])
def shape_gap(a, b, lag=31):
    """1 - (best correlation over +-lag ms)^2, the misfit used by the decision rule."""
    b = b[lag:-lag] - b[lag:-lag].mean(); best = 0
    for l in range(2 * lag + 1):
        w = a[l:l + len(b)]; w = w - w.mean(); best = max(best, np.dot(w, b) / (np.linalg.norm(w) * np.linalg.norm(b) + 1e-12))
    return 1 - best ** 2
noise, snr, beats, pts, bad, first = [], [], [], [], 0, None
for h in heads:
    try: rec = wfdb.rdrecord(str(h.with_suffix("")))
    except Exception as x: bad += 1; continue
    c = channels(rec)
    if c is None or rec.fs != 1000: bad += 1; continue
    if first is None: first = dict(record=str(h), channels=c[3], bipolar=c[3][c[1]], unipolar=[c[3][i] for i in c[2]], check=c[4]); print("CHECK THESE CHANNEL NAMES:", json.dumps(first), flush=True)
    ecg = np.abs(np.diff(np.nan_to_num(rec.p_signal[:, c[0]]), axis=0)).sum(1); env = np.convolve(ecg, np.ones(41) / 41, "same")
    pk, _ = find_peaks(env, distance=350, height=.5 * env.max(), prominence=.4 * env.max()); u = np.nan_to_num(rec.p_signal[:, c[2][0]])
    cs = np.r_[0, np.cumsum(env)]; q = cs[365:] - cs[:-365]; i = int(np.argmin(q[: len(u) - 365])); seg = u[i:i + 365]      # quietest stretch of the SURFACE leads, not of the electrogram
    seg = seg - np.polyval(np.polyfit(np.arange(365), seg, 1), np.arange(365))
    bw = [u[p - 100:p + 250] for p in pk if p >= 100 and p + 250 <= len(u)]
    if not bw or np.ptp(bw[-1]) < .05: bad += 1; continue
    p2p = np.ptp(bw[-1]); noise.append(np.interp(np.arange(NT) * DT, np.arange(365), seg) / p2p); snr.append(seg.std() / p2p)
    bp = np.ptp(np.nan_to_num(rec.p_signal[:, c[1]]))
    for a, b in zip(bw[:-1], bw[1:]): beats.append((shape_gap(a, b), abs(np.log(np.ptp(a) / np.ptp(b)))))
    lab = None
    try: s = wfdb.rdann(str(h.with_suffix("")), "annotation_consensus"); lab = next((x for x in list(s.symbol) + list(s.aux_note) if x.strip() in ("P", "A", "U")), None)
    except Exception: pass
    pts.append((h.parent.name, h.stem, bw[-1], float(bp), lab))
# neighbouring points: same patient, at most 3 mm apart
near, note = [], []
for pt in sorted({p[0] for p in pts}):
    f = next(iter((next(h for h in heads if h.parent.name == pt).parent).glob("*POS_POINTS*")), None)
    if f is None: note.append(pt + ": no POS_POINTS file"); continue
    tab = [[float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", l)] for l in f.read_text(errors="ignore").splitlines()]; tab = [t for t in tab if len(t) >= 3]
    stem = sorted((h.stem for h in heads if h.parent.name == pt), key=lambda s: [int(x) for x in re.findall(r"\d+", s)] or [0]); num = lambda s: int((re.findall(r"\d+", s) or ["-1"])[-1])
    if len(tab) and len(tab[0]) >= 4 and {int(t[0]) for t in tab} >= {num(s) for s in stem}: xyz = {s: {int(t[0]): t[-3:] for t in tab}[num(s)] for s in stem}
    elif len(tab) == len(stem): xyz = {s: t[-3:] for s, t in zip(stem, tab)}
    else: note.append(f"{pt}: {len(tab)} positions for {len(stem)} records, not used"); continue
    me = [p for p in pts if p[0] == pt]; X = np.array([xyz[p[1]] for p in me])
    for i, j in cKDTree(X).query_pairs(3.0): near.append((shape_gap(me[i][2], me[j][2]), abs(np.log(np.ptp(me[i][2]) / np.ptp(me[j][2])))))
noise = np.array(noise, np.float32); lim = np.quantile(snr, .99); noise = noise[np.array(snr) <= lim]
np.savez_compressed(OUT / "argo_noise.npz", noise=noise)
qs = lambda v: dict(n=len(v), q10=float(np.quantile(v, .1)), median=float(np.median(v)), q90=float(np.quantile(v, .9))) if len(v) else None
res = dict(first_record=first, records=len(heads), used=len(pts), unusable=bad, noise_rms_over_ptp=qs(snr), beat_to_beat=dict(shape_misfit=qs([b[0] for b in beats]), abs_log_amplitude_ratio=qs([b[1] for b in beats])),
           neighbours_3mm=dict(shape_misfit=qs([b[0] for b in near]), abs_log_amplitude_ratio=qs([b[1] for b in near]), notes=note),
           labels={str(k): sum(p[4] == k for p in pts) for k in {p[4] for p in pts}})
json.dump(res, open(OUT / "argo_summary.json", "w"), indent=1); print(json.dumps(res, indent=1))
