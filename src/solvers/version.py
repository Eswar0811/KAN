"""Frozen version record for src/solvers/aliev_panfilov_fd.py.

Every dataset generated from this point forward should record
FD_SOLVER_VERSION (or the full dict below) in its metadata, so any dataset
can be traced back to which boundary-condition implementation and validated
convergence order produced it. See results/reference_solver_revision/ for the
full verification (results/numerical_validation/ for the original diagnosis
in Stage 8.7).
"""
from __future__ import annotations

FD_SOLVER_VERSION = "1.1.0"

# Phase 0.3: human-readable alias for FD_SOLVER_VERSION, used in dataset
# run_summary.json files and the src.utils.dataset load-time guard. Not a
# second, independent version number -- it names the same Stage 8.8 boundary-
# condition correction (mode="edge" -> mode="reflect") that FD_SOLVER_VERSION
# already identifies numerically. Any dataset generated at FD_SOLVER_VERSION
# "1.1.0" or later is "v2_reflect"; anything generated before (no
# solver_version field at all -- see data/archive/generated_v1_preStage8.8/)
# is "v1_edge".
DATA_VERSION = "v2_reflect"
LEGACY_DATA_VERSION = "v1_edge"

FD_SOLVER_INFO = {
    "version": FD_SOLVER_VERSION,
    "boundary_condition": "no-flux (Neumann), 2nd-order ghost cells via numpy mode='reflect' padding in laplacian_no_flux (src/solvers/mesh_utils.py)",
    "previous_boundary_condition": "no-flux via mode='edge' padding (1st-order accurate only) -- used by every dataset generated before this version; see data/archive/",
    "convergence_order_verified": 2.022,
    "convergence_order_theoretical": 2.0,
    "verification_method": "manufactured solution (V_exact = cos(kx*x)*cos(ky*y)*exp(-t), homogeneous Neumann BC), L2 error under mesh refinement, dx in [0.30, 0.15, 0.075, 0.0375]",
    "verification_artifacts": "results/reference_solver_revision/solver_correction_verification.json, convergence_before_after.png",
    "validation_date": "2026-07-08",
    "stage": "8.8 (corrects the 1st-order boundary condition diagnosed in Stage 8.7)",
}
