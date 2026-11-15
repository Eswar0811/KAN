"""3-D coordinate twins (x, y, z, t) -> (V, W) for Phase 5 of
HEART_SIMULATION_IMPLEMENTATION_GUIDE.md: MLP (same width as
`src.security.forgery.FieldTwin`), Chebyshev KAN and B-spline KAN backbones
(the repo's own layers, via their `n_inputs=4` / `forward_normalized` path).
Inputs are normalised to [-1, 1] inside `forward` from the mesh bounding box
and T, so autograd derivatives are w.r.t. physical coordinates (as FieldTwin).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.bspline_kan import BSplineKAN
from src.models.chebykan import ChebyKAN


def mlp(dims: list[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.Tanh())
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    return net


class FieldTwin3D(nn.Module):
    """(x, y, z, t) -> (V, W). backbone in {"mlp", "chebykan", "bspline_kan"}."""

    def __init__(self, bbox_min, bbox_max, T: float, backbone: str = "mlp",
                 kan_hidden: tuple[int, ...] = (32, 32), kan_degree: int = 8):
        super().__init__()
        self.register_buffer("lo", torch.as_tensor(bbox_min, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(bbox_max, dtype=torch.float32))
        self.T = float(T)
        self.backbone = backbone
        if backbone == "mlp":
            self.net = mlp([4, 128, 128, 128, 128, 2])
        elif backbone == "chebykan":
            self.net = ChebyKAN(hidden_dims=kan_hidden, degree=kan_degree, n_inputs=4)
        elif backbone == "bspline_kan":
            self.net = BSplineKAN(hidden_dims=kan_hidden, degree=kan_degree, n_inputs=4)
        else:
            raise ValueError(f"unknown backbone {backbone!r}")

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        X = torch.cat([x, y, z], -1)
        Xn = 2 * (X - self.lo) / (self.hi - self.lo) - 1
        z4 = torch.cat([Xn, 2 * t / self.T - 1], -1)
        return self.net(z4) if self.backbone == "mlp" else self.net.forward_normalized(z4)
