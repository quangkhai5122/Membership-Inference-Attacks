from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Iterable

import numpy as np
from scipy import sparse

from .types import GraphData
from .utils import stable_seed


@dataclass(frozen=True)
class CSBMConfig:
    num_nodes: int = 800
    feature_dim: int = 16
    avg_degree: float = 16.0
    lambda_value: float = 0.4
    snr: float = 1.0
    sigma: float = 1.0
    latent_heterogeneity: float = 0.0
    seed: int = 1000


def csbm_probabilities(num_nodes: int, avg_degree: float, lambda_value: float) -> tuple[float, float]:
    """Finite-n p/q parameterization for balanced classes.

    The expected degree is exactly ``avg_degree`` for a balanced label vector
    (up to the one-node imbalance when n is odd).
    """

    if num_nodes < 4:
        raise ValueError("num_nodes must be at least 4")
    if not 0.0 <= avg_degree < num_nodes - 1:
        raise ValueError("avg_degree must lie in [0, num_nodes - 1)")
    if not -1.0 <= lambda_value <= 1.0:
        raise ValueError("lambda_value must lie in [-1, 1]")
    denominator = num_nodes - 1.0 - lambda_value
    p = avg_degree * (1.0 + lambda_value) / denominator
    q = avg_degree * (1.0 - lambda_value) / denominator
    if max(p, q) > 1.0 + 1e-12:
        raise ValueError(f"Invalid dense CSBM probabilities p={p:.4g}, q={q:.4g}")
    return float(min(p, 1.0)), float(min(q, 1.0))


def _balanced_labels(num_nodes: int, seed: int) -> np.ndarray:
    y = np.ones(num_nodes, dtype=np.int8)
    y[: num_nodes // 2] = -1
    np.random.default_rng(seed).shuffle(y)
    return y


def _balanced_latent(labels: np.ndarray, seed: int) -> np.ndarray:
    """Zero-mean, unit-variance latent heterogeneity within every class."""

    rng = np.random.default_rng(seed)
    latent = np.zeros(labels.size, dtype=np.float64)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        values = rng.normal(size=indices.size)
        values -= values.mean()
        scale = values.std(ddof=0)
        if scale > 0:
            values /= scale
        latent[indices] = values
    return latent


def generate_csbm(config: CSBMConfig) -> GraphData:
    if config.snr < 0 or config.sigma <= 0:
        raise ValueError("snr must be nonnegative and sigma must be positive")
    if not isfinite(config.latent_heterogeneity) or config.latent_heterogeneity < 0:
        raise ValueError("latent_heterogeneity must be finite and nonnegative")

    label_seed = stable_seed(config.seed, "labels")
    graph_seed = stable_seed(config.seed, "edges")
    feature_seed = stable_seed(config.seed, "features")
    latent_seed = stable_seed(config.seed, "heterogeneity")
    y = _balanced_labels(config.num_nodes, label_seed)

    upper_i, upper_j = np.triu_indices(config.num_nodes, k=1)
    pair_sign = y[upper_i].astype(np.float64) * y[upper_j].astype(np.float64)
    if config.latent_heterogeneity == 0.0:
        pair_lambda = np.full(pair_sign.size, config.lambda_value, dtype=np.float64)
    else:
        latent = _balanced_latent(y, latent_seed)
        node_lambda = config.lambda_value + config.latent_heterogeneity * latent
        if np.max(np.abs(node_lambda)) >= 0.98:
            raise ValueError(
                "latent_heterogeneity pushes node-specific lambda outside (-0.98, 0.98); "
                "use the degree-preserving rewiring intervention for larger heterogeneity"
            )
        pair_lambda = 0.5 * (node_lambda[upper_i] + node_lambda[upper_j])

    weights = 1.0 + pair_lambda * pair_sign
    target_edges = 0.5 * config.num_nodes * config.avg_degree
    base_probability = target_edges / max(float(weights.sum()), 1.0)
    probabilities = base_probability * weights
    if probabilities.max(initial=0.0) > 1.0 + 1e-12:
        raise ValueError("Requested CSBM is too dense for the selected heterogeneity")
    uniforms = np.random.default_rng(graph_seed).random(probabilities.size)
    keep = uniforms < probabilities
    row = np.concatenate([upper_i[keep], upper_j[keep]])
    col = np.concatenate([upper_j[keep], upper_i[keep]])
    adjacency = sparse.csr_matrix(
        (np.ones(row.size, dtype=np.float64), (row, col)),
        shape=(config.num_nodes, config.num_nodes),
    )

    mu = np.zeros(config.feature_dim, dtype=np.float64)
    mu[0] = config.snr * config.sigma
    noise = np.random.default_rng(feature_seed).normal(
        scale=config.sigma, size=(config.num_nodes, config.feature_dim)
    )
    x = y[:, None].astype(np.float64) * mu[None, :] + noise

    degrees = np.asarray(adjacency.sum(axis=1)).ravel()
    edge_u, edge_v = sparse.triu(adjacency, k=1).nonzero()
    edge_h = float(np.mean(y[edge_u] == y[edge_v])) if edge_u.size else float("nan")
    graph_id = f"csbm-{config.seed}-{config.lambda_value:+.4f}-{config.avg_degree:g}"
    return GraphData(
        x=x,
        y=y.astype(np.int64),
        adjacency=adjacency,
        graph_id=graph_id,
        mu=mu,
        sigma=float(config.sigma),
        metadata={
            "generator": "balanced_csbm",
            "seed": config.seed,
            "lambda": config.lambda_value,
            "avg_degree_target": config.avg_degree,
            "avg_degree_realized": float(degrees.mean()),
            "snr": config.snr,
            "edge_homophily": edge_h,
            "latent_heterogeneity": config.latent_heterogeneity,
            "label_seed": label_seed,
            "graph_seed": graph_seed,
            "feature_seed": feature_seed,
        },
    )


def _local_homophily_state(adjacency: sparse.csr_matrix, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    degrees = np.asarray(adjacency.sum(axis=1)).ravel().astype(np.int64)
    same_counts = np.zeros(y.size, dtype=np.int64)
    rows, cols = adjacency.nonzero()
    np.add.at(same_counts, rows, (y[rows] == y[cols]).astype(np.int64))
    valid = degrees > 0
    local = np.zeros(y.size, dtype=np.float64)
    local[valid] = same_counts[valid] / degrees[valid]
    return degrees, same_counts, float(local[valid].mean()), float(local[valid].var(ddof=0))


def degree_preserving_homophily_rewire_path(
    graph: GraphData,
    strengths: Iterable[float],
    seed: int,
    *,
    mean_tolerance: float = 0.005,
    proposals_per_edge: int = 40,
) -> dict[float, GraphData]:
    """Create nested rewiring checkpoints along one common proposal stream.

    Positive strengths increase and negative strengths decrease the
    unweighted local-homophily variance. Every accepted swap exactly preserves
    each node's degree and the total count of homophilous edges. The local mean
    is additionally constrained to stay within ``mean_tolerance`` of the base.
    All nonzero strengths must have one sign; checkpoints are therefore paired
    and nested rather than being independent stochastic interventions.
    """

    requested = sorted({float(value) for value in strengths}, key=abs)
    if not requested:
        raise ValueError("at least one rewiring strength is required")
    nonzero = [value for value in requested if value != 0.0]
    signs = {int(np.sign(value)) for value in nonzero}
    if len(signs) > 1:
        raise ValueError("a rewiring path may contain only one nonzero direction")
    results: dict[float, GraphData] = {
        value: graph for value in requested if value == 0.0
    }
    if not nonzero:
        return results

    adjacency = graph.adjacency.tocsr()
    edge_u, edge_v = sparse.triu(adjacency, k=1).nonzero()
    edges = [(int(u), int(v)) for u, v in zip(edge_u.tolist(), edge_v.tolist())]
    edge_set = set(edges)
    if len(edges) < 2:
        results.update({value: graph for value in nonzero})
        return results

    degrees, same_counts, base_mean, current_var = _local_homophily_state(adjacency, graph.y)
    base_var = float(current_var)
    valid = degrees > 0
    current_h = np.zeros(graph.num_nodes, dtype=np.float64)
    current_h[valid] = same_counts[valid] / degrees[valid]
    current_sum = float(current_h[valid].sum())
    current_sumsq = float(np.square(current_h[valid]).sum())
    target_accepts = {
        value: max(1, int(round(abs(value) * len(edges)))) for value in nonzero
    }
    checkpoints = sorted(nonzero, key=lambda value: (target_accepts[value], abs(value)))
    max_target = max(target_accepts.values())
    max_proposals = max(max_target, proposals_per_edge * len(edges))
    direction = float(next(iter(signs)))
    rng = np.random.default_rng(seed)
    accepted = 0
    checkpoint_index = 0

    def snapshot(strength: float) -> GraphData:
        sorted_edges = np.asarray(sorted(edge_set), dtype=np.int64)
        row = np.concatenate([sorted_edges[:, 0], sorted_edges[:, 1]])
        col = np.concatenate([sorted_edges[:, 1], sorted_edges[:, 0]])
        rewired = sparse.csr_matrix(
            (np.ones(row.size, dtype=np.float64), (row, col)), shape=adjacency.shape
        )
        metadata = dict(graph.metadata)
        metadata.update(
            {
                "rewire_strength": float(strength),
                "rewire_seed": int(seed),
                "rewire_accepted": int(accepted),
                "rewire_target_accepts": int(target_accepts[strength]),
                "local_homophily_mean_before": float(base_mean),
                "local_homophily_mean_after": float(current_sum / int(valid.sum())),
                "local_homophily_var_before": base_var,
                "local_homophily_var_after": float(current_var),
                "rewire_path_nested": True,
            }
        )
        return replace(
            graph,
            adjacency=rewired,
            graph_id=(
                f"{graph.graph_id}-rewire-{strength:+.6f}-seed-{int(seed)}"
            ),
            metadata=metadata,
        )

    for _ in range(max_proposals):
        if accepted >= max_target:
            break
        first, second = rng.choice(len(edges), size=2, replace=False)
        a, b = edges[int(first)]
        c, d = edges[int(second)]
        if len({a, b, c, d}) < 4:
            continue
        if rng.random() < 0.5:
            candidates = ((min(a, c), max(a, c)), (min(b, d), max(b, d)))
        else:
            candidates = ((min(a, d), max(a, d)), (min(b, c), max(b, c)))
        e1, e2 = candidates
        if e1 == e2 or e1 in edge_set or e2 in edge_set:
            continue
        old_hom = int(graph.y[a] == graph.y[b]) + int(graph.y[c] == graph.y[d])
        new_hom = int(graph.y[e1[0]] == graph.y[e1[1]]) + int(graph.y[e2[0]] == graph.y[e2[1]])
        if old_hom != new_hom:
            continue

        delta: dict[int, int] = {node: 0 for node in (a, b, c, d)}
        for u, v in ((a, b), (c, d)):
            value = int(graph.y[u] == graph.y[v])
            delta[u] -= value
            delta[v] -= value
        for u, v in (e1, e2):
            value = int(graph.y[u] == graph.y[v])
            delta[u] += value
            delta[v] += value

        new_sum = current_sum
        new_sumsq = current_sumsq
        updated: dict[int, float] = {}
        for node, count_delta in delta.items():
            old_value = current_h[node]
            new_value = (same_counts[node] + count_delta) / degrees[node]
            updated[node] = float(new_value)
            new_sum += new_value - old_value
            new_sumsq += new_value * new_value - old_value * old_value
        new_mean = new_sum / int(valid.sum())
        if abs(new_mean - base_mean) > mean_tolerance:
            continue
        new_var = new_sumsq / int(valid.sum()) - new_mean * new_mean
        if direction * (new_var - current_var) <= 1e-15:
            continue

        old1, old2 = edges[int(first)], edges[int(second)]
        edge_set.remove(old1)
        edge_set.remove(old2)
        edge_set.add(e1)
        edge_set.add(e2)
        edges[int(first)] = e1
        edges[int(second)] = e2
        for node, count_delta in delta.items():
            same_counts[node] += count_delta
            current_h[node] = updated[node]
        current_sum, current_sumsq, current_var = new_sum, new_sumsq, float(new_var)
        accepted += 1
        while (
            checkpoint_index < len(checkpoints)
            and accepted >= target_accepts[checkpoints[checkpoint_index]]
        ):
            value = checkpoints[checkpoint_index]
            results[value] = snapshot(value)
            checkpoint_index += 1

    # If the proposal budget cannot reach a requested checkpoint, retain the
    # final achieved graph but preserve the requested target in metadata.  The
    # E6 feasibility gate will mark that dose as unattained; no tolerance is
    # relaxed and no run is aborted.
    while checkpoint_index < len(checkpoints):
        value = checkpoints[checkpoint_index]
        results[value] = snapshot(value)
        checkpoint_index += 1
    return results


def degree_preserving_homophily_rewire(
    graph: GraphData,
    strength: float,
    seed: int,
    *,
    mean_tolerance: float = 0.005,
    proposals_per_edge: int = 40,
) -> GraphData:
    """Return one checkpoint from a constrained, provenance-safe rewire path."""

    return degree_preserving_homophily_rewire_path(
        graph,
        [float(strength)],
        seed,
        mean_tolerance=mean_tolerance,
        proposals_per_edge=proposals_per_edge,
    )[float(strength)]
