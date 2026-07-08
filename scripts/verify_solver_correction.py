"""Stage 8.8, Part 1: verify the corrected FD solver recovers 2nd-order
convergence, documenting the previous (mode="edge") vs. corrected
(mode="reflect") error side by side. The "previous" variant is reimplemented
locally here (not imported from mesh_utils.py, which now only has the fix) so
the historical comparison stays available without reverting the fix.

Usage:
    python scripts/verify_solver_correction.py
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.solvers.mesh_utils import laplacian_no_flux as laplacian_no_flux_corrected

OUT_DIR = REPO_ROOT / "results" / "reference_solver_revision"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def laplacian_no_flux_previous(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The pre-Stage-8.8 implementation (mode="edge"), kept here only for the
    documented before/after comparison -- not used anywhere else.
    """
    padded = np.pad(field, pad_width=1, mode="edge")
    lap_y = (padded[2:, 1:-1] - 2.0 * padded[1:-1, 1:-1] + padded[:-2, 1:-1]) / dy**2
    lap_x = (padded[1:-1, 2:] - 2.0 * padded[1:-1, 1:-1] + padded[1:-1, :-2]) / dx**2
    return lap_x + lap_y


def mms_error_sweep(lap_fn, dx_values: list[float], Lx: float = 4.8, T: float = 0.2, D: float = 1.0) -> list[float]:
    kx, ky = np.pi / Lx, np.pi / Lx

    def V_exact(x, y, t):
        return np.cos(kx * x) * np.cos(ky * y) * np.exp(-t)

    def source(x, y, t):
        return V_exact(x, y, t) * (D * (kx**2 + ky**2) - 1.0)

    errors = []
    for dx in dx_values:
        nx = max(4, int(round(Lx / dx)) + 1)
        dt = 0.2 * dx**2 / (4 * D)
        n_steps = int(round(T / dt))
        x = np.arange(nx) * dx
        y = np.arange(nx) * dx
        X, Y = np.meshgrid(x, y)
        V = V_exact(X, Y, 0.0)
        t = 0.0
        for _ in range(n_steps):
            lap = lap_fn(V, dx, dx)
            V = V + dt * (D * lap + source(X, Y, t))
            t += dt
        errors.append(float(np.sqrt(np.mean((V - V_exact(X, Y, t)) ** 2))))
    return errors


def main() -> None:
    print("=== Stage 8.8 Part 1: FD Solver Correction Verification ===")
    dx_values = [0.30, 0.15, 0.075, 0.0375]

    prev_errors = mms_error_sweep(laplacian_no_flux_previous, dx_values)
    corr_errors = mms_error_sweep(laplacian_no_flux_corrected, dx_values)

    prev_order = float(np.polyfit(np.log(dx_values), np.log(prev_errors), 1)[0])
    corr_order = float(np.polyfit(np.log(dx_values), np.log(corr_errors), 1)[0])

    print(f"Previous (mode='edge'):    errors={[f'{e:.4e}' for e in prev_errors]}, order={prev_order:.3f}")
    print(f"Corrected (mode='reflect'): errors={[f'{e:.4e}' for e in corr_errors]}, order={corr_order:.3f}")

    passed = corr_order >= 1.85  # allow modest slack around the theoretical 2.0
    print(f"\nSecond-order convergence {'CONFIRMED' if passed else 'NOT CONFIRMED'} (order={corr_order:.3f}, threshold=1.85)")
    if not passed:
        print("STOPPING per Part 1's instruction: do not proceed unless second-order convergence is recovered.")
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.loglog(dx_values, prev_errors, "o-", color="firebrick", label=f"previous, mode='edge' (order={prev_order:.2f})")
    ax.loglog(dx_values, corr_errors, "s-", color="seagreen", label=f"corrected, mode='reflect' (order={corr_order:.2f})")
    ref = np.array(dx_values)
    ax.loglog(ref, corr_errors[0] * (ref / ref[0]) ** 2, "k--", alpha=0.5, label="2nd-order reference slope")
    ax.loglog(ref, prev_errors[0] * (ref / ref[0]) ** 1, "k:", alpha=0.5, label="1st-order reference slope")
    ax.set_xlabel("dx")
    ax.set_ylabel("L2 error vs. manufactured solution")
    ax.set_title("FD boundary condition correction: convergence order")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "convergence_before_after.png", dpi=150)
    plt.close(fig)

    result = {
        "dx_values": dx_values,
        "previous_mode_edge": {"errors": prev_errors, "order": prev_order},
        "corrected_mode_reflect": {"errors": corr_errors, "order": corr_order},
        "second_order_confirmed": passed,
    }
    with open(OUT_DIR / "solver_correction_verification.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved verification data and plot to {OUT_DIR}")


if __name__ == "__main__":
    main()
