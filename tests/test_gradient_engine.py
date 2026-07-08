"""Unit tests for src/diagnostics/gradient_engine.py against tiny MLPPINN and
ChebyKAN instances: shape correctness, no NaNs, determinism, and the
identical-point sanity check (same input -> same gradient -> cosine similarity
exactly 1). Run with `pytest tests/test_gradient_engine.py` or
`python tests/test_gradient_engine.py`.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np

from src.diagnostics.correlation_utils import cosine_similarity_matrix
from src.diagnostics.gradient_engine import compute_gradient_matrix
from src.models.chebykan import ChebyKAN
from src.models.mlp_pinn import MLPPINN
from src.solvers.aliev_panfilov_fd import AlievPanfilovParams, StimulusProtocol

PARAMS = AlievPanfilovParams()
STIM = StimulusProtocol()
LX = 10.0


def _random_points(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "x": rng.uniform(0, LX, n),
        "y": rng.uniform(0, LX, n),
        "t": rng.uniform(0, 5.0, n),
        "D": np.ones(n),
    }


def _count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_mlp_gradient_matrix_shape_and_finite():
    model = MLPPINN(hidden_dims=(8, 8))
    pts = _random_points(12)
    G, norms = compute_gradient_matrix(model, pts["x"], pts["y"], pts["t"], pts["D"], PARAMS, STIM, LX, batch_size=5)
    assert G.shape == (12, _count_params(model))
    assert np.isfinite(G).all()
    assert norms.shape == (12,)
    assert np.allclose(norms, np.linalg.norm(G, axis=1))


def test_chebykan_gradient_matrix_shape_and_finite():
    model = ChebyKAN(hidden_dims=(8, 8), degree=5, Lx=LX, Ly=LX, T=5.0)
    pts = _random_points(12)
    G, norms = compute_gradient_matrix(model, pts["x"], pts["y"], pts["t"], pts["D"], PARAMS, STIM, LX, batch_size=5)
    assert G.shape == (12, _count_params(model))
    assert np.isfinite(G).all()


def test_batch_size_does_not_change_result():
    # Chunking is purely a memory/compute-efficiency device -- the actual
    # per-point gradients must match regardless of batch_size, up to floating-
    # point non-associativity (different batch composition -> different
    # reduction order in the shared forward pass). rtol, not atol: an
    # untrained model's random V can land near the AP kinetics' V=-mu2
    # singularity (mu1*W/(V+mu2)), producing individual gradient norms in the
    # tens of thousands, where tiny relative rounding differences are large in
    # absolute terms. A well-trained model keeps V in [0, 1], far from this.
    model = MLPPINN(hidden_dims=(8, 8))
    pts = _random_points(10)
    G1, _ = compute_gradient_matrix(model, pts["x"], pts["y"], pts["t"], pts["D"], PARAMS, STIM, LX, batch_size=3)
    G2, _ = compute_gradient_matrix(model, pts["x"], pts["y"], pts["t"], pts["D"], PARAMS, STIM, LX, batch_size=10)
    assert np.allclose(G1, G2, rtol=1e-3, atol=1e-4)


def test_deterministic_across_calls():
    model = MLPPINN(hidden_dims=(8, 8))
    pts = _random_points(8)
    G1, _ = compute_gradient_matrix(model, pts["x"], pts["y"], pts["t"], pts["D"], PARAMS, STIM, LX, batch_size=4)
    G2, _ = compute_gradient_matrix(model, pts["x"], pts["y"], pts["t"], pts["D"], PARAMS, STIM, LX, batch_size=4)
    assert np.array_equal(G1, G2)


def test_identical_points_have_cosine_similarity_one():
    # Same (x, y, t, D) fed twice must produce identical gradients, so their
    # cosine similarity should be exactly 1 -- a basic sanity check that
    # per-point isolation (retain_graph loop) isn't leaking cross-point terms.
    model = MLPPINN(hidden_dims=(8, 8))
    pts = _random_points(5)
    x = np.concatenate([pts["x"], pts["x"][:1]])
    y = np.concatenate([pts["y"], pts["y"][:1]])
    t = np.concatenate([pts["t"], pts["t"][:1]])
    D = np.concatenate([pts["D"], pts["D"][:1]])

    G, _ = compute_gradient_matrix(model, x, y, t, D, PARAMS, STIM, LX, batch_size=3)
    C = cosine_similarity_matrix(G)
    assert np.isclose(C[0, -1], 1.0, atol=1e-4)


if __name__ == "__main__":
    from tests._runner import run_module_tests
    import sys as _sys

    run_module_tests(_sys.modules[__name__])
