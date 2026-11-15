"""Frozen version record for src/solvers/fenton_karma_fd.py.

Stage 9 requirement: "identical solver-version metadata" to the Aliev-
Panfilov FD solver. The boundary-condition implementation is literally the
same function (src/solvers/mesh_utils.py's laplacian_no_flux, reflect-padded,
2nd-order accurate no-flux Neumann BC) called by both solvers, so the
boundary-condition/convergence-order fields below are copied verbatim from
FD_SOLVER_INFO (src/solvers/version.py) rather than re-derived: the
manufactured-solution verification in results/reference_solver_revision/
already covers this operator for any reaction-diffusion PDE built on top of
it, Fenton-Karma included. Only the reaction-kinetics-specific fields
(version string, stage) are new.
"""
from __future__ import annotations

from src.solvers.version import DATA_VERSION, FD_SOLVER_INFO

FK_SOLVER_VERSION = "1.0.0"

# Same DATA_VERSION alias as src/solvers/version.py -- the FK solver shares
# the identical (already-fixed) laplacian_no_flux boundary operator, so its
# datasets are "v2_reflect" too, not a separately-versioned scheme.
FK_DATA_VERSION = DATA_VERSION

FK_SOLVER_INFO = {
    "version": FK_SOLVER_VERSION,
    "boundary_condition": FD_SOLVER_INFO["boundary_condition"],
    "convergence_order_verified": FD_SOLVER_INFO["convergence_order_verified"],
    "convergence_order_theoretical": FD_SOLVER_INFO["convergence_order_theoretical"],
    "verification_method": FD_SOLVER_INFO["verification_method"] + " (shared laplacian_no_flux operator, verified once for src/solvers/mesh_utils.py and reused unmodified by both the Aliev-Panfilov and Fenton-Karma solvers)",
    "verification_artifacts": FD_SOLVER_INFO["verification_artifacts"],
    "validation_date": FD_SOLVER_INFO["validation_date"],
    "stage": "9 (Fenton-Karma generalization of the Stage 8.8 Aliev-Panfilov solver; reuses mesh_utils.laplacian_no_flux and SolverConfig/StimulusProtocol unmodified)",
    "reaction_kinetics": "Fenton-Karma minimal 3-variable model (Fenton & Karma, Chaos 1998), nondimensionalized into this repo's existing length/time units; p, q gates implemented as smooth sigmoid approximations (width=FentonKarmaParams.gate_smoothing) of the exact Heaviside step, identically in both the FD solver and the PINN physics residual (src/models/fk_losses.py).",
}
