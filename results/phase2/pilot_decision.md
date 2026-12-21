# Phase 2 pilot (mlp, seed 0, b = 0.2/0.4/1.0) - Kaggle notebook27c072964e, GPU T4x2, 350 s
SOLVER line matches the implementation guide (246/0/0/0 inactive scar nodes; K_own 2.171/2.637/1.929/1.178;
remote 0.00/0.644/0.399/2.051 %).
Reference twin remote_rms_pct: 6000 steps = 0.756 %, 20000 steps = 0.460 %  (rule threshold 0.40 %).
DECISION: full run uses 20000 steps. Even at 20000 the reference twin error (0.46 %) exceeds the b=0.4 solver
remote signal (0.40 %): word the finding as "twin fitting error exceeds the slow-conduction remote signal".
Pilot twin rows (20000 steps): ref K_own 4.16 | b=0.2 K_own 1.17 remote 0.714 | b=0.4 K_own 1.12 remote 0.636 | b=1.0 K_own 1.00 remote 2.138.

CORRECTION (Fix 9, 2026-12-19): with 8 seeds the reference twin's own remote error is 0.458% (MLP), 0.354% (ChebyKAN), 0.364%
(B-spline KAN). Only the MLP exceeds the 0.40% solver signal, so the wording 'twin fitting error exceeds the signal' must name the MLP.
See results/phase2/remote_separation.json and paper_numbers.json: fitting_error_vs_signal.
