from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import svds


@dataclass(frozen=True)
class GraphOperator:
    matrix: sparse.csr_matrix
    active_mask: np.ndarray
    aggregation: str
    include_self: bool

    @property
    def degree(self) -> np.ndarray:
        if self.aggregation == "mean":
            # Nonzero count, not row sum (which equals one for non-isolates).
            return np.diff(self.matrix.indptr).astype(np.float64)
        return np.asarray(self.matrix.sum(axis=1)).ravel()

    def aggregate(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.matrix @ np.asarray(x, dtype=np.float64))


def build_operator(
    adjacency: sparse.spmatrix,
    *,
    active_mask: np.ndarray | None = None,
    aggregation: str = "mean",
    include_self: bool = False,
) -> GraphOperator:
    """Build a sum or row-mean graph operator on an explicitly active subgraph."""

    adjacency = sparse.csr_matrix(adjacency, dtype=np.float64)
    n = adjacency.shape[0]
    if adjacency.shape != (n, n):
        raise ValueError("adjacency must be square")
    if active_mask is None:
        active = np.ones(n, dtype=bool)
    else:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != (n,):
            raise ValueError("active_mask shape mismatch")
    mask = sparse.diags(active.astype(np.float64))
    induced = (mask @ adjacency @ mask).tocsr()
    diagonal = induced.diagonal()
    if np.any(diagonal != 0.0):
        induced = (induced - sparse.diags(diagonal)).tocsr()
        induced.eliminate_zeros()
    if include_self:
        induced = (induced + sparse.diags(active.astype(np.float64))).tocsr()
    if aggregation == "sum":
        matrix = induced
    elif aggregation == "mean":
        degrees = np.asarray(induced.sum(axis=1)).ravel()
        inverse = np.zeros(n, dtype=np.float64)
        inverse[degrees > 0] = 1.0 / degrees[degrees > 0]
        matrix = (sparse.diags(inverse) @ induced).tocsr()
    else:
        raise ValueError("aggregation must be 'mean' or 'sum'")
    return GraphOperator(matrix=matrix, active_mask=active, aggregation=aggregation, include_self=include_self)


def operator_for_protocol(
    adjacency: sparse.spmatrix,
    member_mask: np.ndarray,
    protocol: str,
    state: str,
    *,
    aggregation: str = "mean",
    include_self: bool = False,
) -> GraphOperator:
    """Resolve a query protocol without overloading ambiguous names such as ``orig``."""

    protocol = protocol.lower()
    state = state.lower()
    if protocol == "full_symmetric":
        active = None
    elif protocol == "induced_symmetric":
        active = member_mask
    elif protocol == "role_asymmetric":
        active = member_mask if state == "member" else None
    else:
        raise ValueError(f"Unknown query protocol: {protocol}")
    return build_operator(adjacency, active_mask=active, aggregation=aggregation, include_self=include_self)


def graph_diagnostics(adjacency: sparse.spmatrix) -> dict[str, float]:
    adjacency = sparse.csr_matrix(adjacency)
    n = adjacency.shape[0]
    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    components, labels = csgraph.connected_components(adjacency, directed=False)
    sizes = np.bincount(labels, minlength=components) if n else np.array([], dtype=int)
    # trace(A^3)/6 for a simple undirected graph.
    triangle_count = float((adjacency @ adjacency).multiply(adjacency).sum() / 6.0)
    connected_triples = float(np.sum(degrees * np.maximum(degrees - 1.0, 0.0) / 2.0))
    global_clustering = 0.0 if connected_triples == 0 else 3.0 * triangle_count / connected_triples
    return {
        "num_nodes": float(n),
        "num_edges": float(adjacency.nnz / 2),
        "avg_degree": float(degrees.mean()) if n else float("nan"),
        "degree_std": float(degrees.std(ddof=0)) if n else float("nan"),
        "isolate_rate": float(np.mean(degrees == 0)) if n else float("nan"),
        "num_components": float(components),
        "largest_component_fraction": float(sizes.max(initial=0) / max(n, 1)),
        "triangle_count": triangle_count,
        "global_clustering": float(global_clustering),
    }


def propagation_spectrum(
    adjacency: sparse.spmatrix,
    *,
    rank: int = 8,
    aggregation: str = "mean",
    include_self: bool = False,
) -> np.ndarray:
    """Return the leading singular values of the message-passing operator.

    The graph-correlated leverage theory depends on ``P P^T``; singular values
    of ``P`` therefore provide a more relevant nuisance signature than raw
    adjacency eigenvalues.  The fixed ``v0`` makes ARPACK deterministic.
    """

    if rank < 1:
        raise ValueError("rank must be positive")
    operator = build_operator(
        adjacency,
        active_mask=None,
        aggregation=aggregation,
        include_self=include_self,
    ).matrix.astype(np.float64)
    n = min(operator.shape)
    if n == 0:
        return np.full(rank, np.nan, dtype=float)
    k = min(int(rank), n)
    if n <= 64 or k >= n:
        values = np.linalg.svd(operator.toarray(), compute_uv=False)
    else:
        values = svds(
            operator,
            k=k,
            which="LM",
            return_singular_vectors=False,
            v0=np.full(n, 1.0 / np.sqrt(n), dtype=float),
        )
    values = np.sort(np.asarray(values, dtype=float))[::-1]
    result = np.full(int(rank), np.nan, dtype=float)
    result[: min(values.size, result.size)] = values[: result.size]
    return result


def propagation_spectral_moments(
    adjacency: sparse.spmatrix,
    *,
    aggregation: str = "mean",
    include_self: bool = False,
) -> dict[str, float]:
    """Return full-spectrum moments relevant to correlated graph leverage.

    ``trace(P P^T)/n`` and ``trace((P P^T)^2)/n`` summarize the complete
    singular-value bulk, complementing the leading singular values used by
    :func:`propagation_spectrum`.  They are exact sparse computations rather
    than a truncated spectral approximation.
    """

    operator = build_operator(
        adjacency,
        active_mask=None,
        aggregation=aggregation,
        include_self=include_self,
    ).matrix.astype(np.float64)
    n = operator.shape[0]
    if n == 0:
        return {
            "propagation_spectral_moment_2": float("nan"),
            "propagation_spectral_moment_4": float("nan"),
        }
    moment_2 = float(operator.multiply(operator).sum() / n)
    gram = (operator @ operator.T).tocsr()
    moment_4 = float(gram.multiply(gram).sum() / n)
    return {
        "propagation_spectral_moment_2": moment_2,
        "propagation_spectral_moment_4": moment_4,
    }
