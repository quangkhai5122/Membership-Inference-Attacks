from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class GraphData:
    """A graph world that exists before membership is sampled."""

    x: np.ndarray
    y: np.ndarray
    adjacency: sparse.csr_matrix
    graph_id: str
    mu: np.ndarray | None = None
    sigma: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = int(self.x.shape[0])
        if self.x.ndim != 2 or self.y.shape != (n,):
            raise ValueError("x must be n x d and y must have shape (n,)")
        if self.adjacency.shape != (n, n):
            raise ValueError("adjacency shape does not match x")
        if np.any(self.adjacency.diagonal() != 0):
            raise ValueError("GraphData adjacency must not contain self loops")

    @property
    def num_nodes(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_features(self) -> int:
        return int(self.x.shape[1])


@dataclass(frozen=True)
class MembershipDesign:
    """Membership mask plus the mechanism that generated it."""

    member_mask: np.ndarray
    sampler: str
    unit: str
    propensity: np.ndarray
    split_id: str
    seed: int
    propensity_method: str = "unspecified"
    propensity_mc_draws: int | None = None

    def __post_init__(self) -> None:
        if self.member_mask.dtype != bool or self.member_mask.ndim != 1:
            raise ValueError("member_mask must be a one-dimensional bool array")
        if self.propensity.shape != self.member_mask.shape:
            raise ValueError("propensity must have one value per node")
        if self.unit not in {"label", "node"}:
            raise ValueError("unit must be 'label' or 'node'")
        # Some graph samplers (notably a finite snowball traversal) do not have
        # a tractable closed-form inclusion propensity.  Represent a wholly
        # unknown propensity vector by NaN rather than by the realized mask or
        # a fabricated probability.  Finite values remain strictly validated.
        if np.any(np.isinf(self.propensity)):
            raise ValueError("propensities must not contain infinities")
        unknown = np.isnan(self.propensity)
        if np.any(unknown) and not np.all(unknown):
            raise ValueError("propensities must be either fully known or fully unknown (all NaN)")
        known = ~unknown
        if np.any((self.propensity[known] < 0.0) | (self.propensity[known] > 1.0)):
            raise ValueError("finite propensities must lie in [0, 1]")
        if self.propensity_mc_draws is not None and self.propensity_mc_draws < 1:
            raise ValueError("propensity_mc_draws must be positive when provided")


@dataclass(frozen=True)
class RidgeFit:
    coef: np.ndarray
    gram_inverse: np.ndarray
    train_design: np.ndarray
    train_targets: np.ndarray
    train_nodes: np.ndarray
    ridge: float
    objective_scale: int

    def decision_function(self, design: np.ndarray) -> np.ndarray:
        return np.asarray(design, dtype=np.float64) @ self.coef
