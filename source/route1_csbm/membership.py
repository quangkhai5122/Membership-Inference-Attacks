from __future__ import annotations

from collections import deque

import numpy as np

from .types import GraphData, MembershipDesign
from .utils import condition_id, stable_seed


def _stratified_uniform(y: np.ndarray, train_ratio: float, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros(y.size, dtype=bool)
    target = int(round(train_ratio * y.size))
    allocated = 0
    classes = np.unique(y)
    for index, label in enumerate(classes):
        nodes = np.flatnonzero(y == label)
        if index == len(classes) - 1:
            take = min(nodes.size, target - allocated)
        else:
            take = min(nodes.size, int(round(train_ratio * nodes.size)))
        if take > 0:
            mask[rng.choice(nodes, size=take, replace=False)] = True
            allocated += take
    if allocated < target:
        remaining = np.flatnonzero(~mask)
        mask[rng.choice(remaining, size=target - allocated, replace=False)] = True
    elif allocated > target:
        selected = np.flatnonzero(mask)
        mask[rng.choice(selected, size=allocated - target, replace=False)] = False
    return mask


def _weighted_sample(weights: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float64)
    weights = np.maximum(weights, 1e-12)
    if not 0 <= size <= weights.size:
        raise ValueError("sample size must lie between zero and the population size")
    mask = np.zeros(weights.size, dtype=bool)
    if size == 0:
        return mask
    if size == weights.size:
        mask[:] = True
        return mask
    # Gumbel top-k realizes weighted sampling without replacement.
    keys = np.log(weights) - np.log(-np.log(rng.uniform(1e-12, 1.0 - 1e-12, size=weights.size)))
    chosen = np.argpartition(keys, -size)[-size:]
    mask[chosen] = True
    return mask


def _estimate_weighted_inclusion_probabilities(
    weights: np.ndarray,
    size: int,
    *,
    draws: int,
    seed: int,
    batch_size: int = 64,
) -> np.ndarray:
    """Monte-Carlo first-order inclusion probabilities for Gumbel top-k.

    The old shortcut ``k*w/sum(w)`` is not the inclusion probability of
    weighted sampling without replacement.  Every Monte-Carlo draw below has
    exactly ``size`` selected nodes, so the estimated propensities sum exactly
    to ``size`` (up to floating-point roundoff).
    """

    weights = np.maximum(np.asarray(weights, dtype=np.float64), 1e-12)
    if int(draws) != draws or draws < 1:
        raise ValueError("propensity_mc_draws must be a positive integer")
    if not 0 <= size <= weights.size:
        raise ValueError("sample size must lie between zero and the population size")
    if size == 0:
        return np.zeros(weights.size, dtype=np.float64)
    if size == weights.size:
        return np.ones(weights.size, dtype=np.float64)
    rng = np.random.default_rng(seed)
    log_weights = np.log(weights)[None, :]
    counts = np.zeros(weights.size, dtype=np.int64)
    remaining = int(draws)
    while remaining > 0:
        current = min(int(batch_size), remaining)
        uniforms = rng.uniform(1e-12, 1.0 - 1e-12, size=(current, weights.size))
        keys = log_weights - np.log(-np.log(uniforms))
        chosen = np.argpartition(keys, -size, axis=1)[:, -size:]
        np.add.at(counts, chosen.ravel(), 1)
        remaining -= current
    return counts.astype(np.float64) / float(draws)


def _local_homophily(graph: GraphData) -> np.ndarray:
    adjacency = graph.adjacency
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    rows, cols = adjacency.nonzero()
    same = np.zeros(graph.num_nodes, dtype=np.float64)
    np.add.at(same, rows, (graph.y[rows] == graph.y[cols]).astype(np.float64))
    result = np.zeros(graph.num_nodes, dtype=np.float64)
    result[degree > 0] = same[degree > 0] / degree[degree > 0]
    return result


def _snowball(graph: GraphData, size: int, rng: np.random.Generator) -> np.ndarray:
    adjacency = graph.adjacency.tocsr()
    selected: set[int] = set()
    queue: deque[int] = deque()
    if size == 0:
        return np.zeros(graph.num_nodes, dtype=bool)
    for label in np.unique(graph.y):
        if len(selected) >= size:
            break
        candidates = np.flatnonzero(graph.y == label)
        if candidates.size:
            node = int(rng.choice(candidates))
            selected.add(node)
            queue.append(node)
    while len(selected) < size and queue:
        node = queue.popleft()
        neighbors = adjacency.indices[adjacency.indptr[node] : adjacency.indptr[node + 1]].copy()
        rng.shuffle(neighbors)
        for neighbor in neighbors:
            neighbor = int(neighbor)
            if neighbor not in selected:
                selected.add(neighbor)
                queue.append(neighbor)
                if len(selected) >= size:
                    break
    if len(selected) < size:
        remaining = np.asarray(sorted(set(range(graph.num_nodes)) - selected), dtype=np.int64)
        fill = rng.choice(remaining, size=size - len(selected), replace=False)
        selected.update(int(value) for value in fill)
    mask = np.zeros(graph.num_nodes, dtype=bool)
    mask[np.asarray(sorted(selected), dtype=np.int64)] = True
    return mask


def sample_membership(
    graph: GraphData,
    *,
    train_ratio: float,
    sampler: str,
    unit: str,
    seed: int,
    bias_strength: float = 2.0,
    propensity_mc_draws: int = 256,
) -> MembershipDesign:
    if not 0.05 <= train_ratio <= 0.95:
        raise ValueError("train_ratio must lie in [0.05, 0.95]")
    if unit not in {"label", "node"}:
        raise ValueError("unit must be 'label' or 'node'")
    if not np.isfinite(bias_strength):
        raise ValueError("bias_strength must be finite")
    sampler = sampler.lower()
    rng = np.random.default_rng(seed)
    size = int(round(train_ratio * graph.num_nodes))
    if sampler in {"uniform", "stratified_uniform"}:
        mask = _stratified_uniform(graph.y, train_ratio, rng)
        propensity = np.full(graph.num_nodes, train_ratio, dtype=np.float64)
        propensity_method = "exact_stratified_uniform"
        effective_mc_draws = None
    elif sampler == "degree_biased":
        degree = np.asarray(graph.adjacency.sum(axis=1)).ravel()
        standardized = (degree - degree.mean()) / max(degree.std(ddof=0), 1e-12)
        weights = np.exp(np.clip(bias_strength * standardized, -20.0, 20.0))
        mask = _weighted_sample(weights, size, rng)
        propensity = _estimate_weighted_inclusion_probabilities(
            weights,
            size,
            draws=propensity_mc_draws,
            seed=stable_seed(seed, sampler, "propensity-mc"),
        )
        propensity_method = "monte_carlo_gumbel_top_k"
        effective_mc_draws = int(propensity_mc_draws)
    elif sampler in {"local_homophily_biased", "profile_biased"}:
        local = _local_homophily(graph)
        standardized = (local - local.mean()) / max(local.std(ddof=0), 1e-12)
        weights = np.exp(np.clip(bias_strength * standardized, -20.0, 20.0))
        mask = _weighted_sample(weights, size, rng)
        propensity = _estimate_weighted_inclusion_probabilities(
            weights,
            size,
            draws=propensity_mc_draws,
            seed=stable_seed(seed, sampler, "propensity-mc"),
        )
        propensity_method = "monte_carlo_gumbel_top_k"
        effective_mc_draws = int(propensity_mc_draws)
    elif sampler == "snowball":
        mask = _snowball(graph, size, rng)
        # Inclusion propensities are not closed form. This field is deliberately
        # NaN rather than pretending the realized mask is a propensity estimate.
        propensity = np.full(graph.num_nodes, np.nan, dtype=np.float64)
        propensity_method = "unavailable_for_snowball"
        effective_mc_draws = None
    else:
        raise ValueError(f"Unknown membership sampler: {sampler}")
    return MembershipDesign(
        member_mask=mask,
        sampler=sampler,
        unit=unit,
        propensity=propensity,
        split_id=condition_id(graph_id=graph.graph_id, sampler=sampler, unit=unit, seed=seed),
        seed=int(seed),
        propensity_method=propensity_method,
        propensity_mc_draws=effective_mc_draws,
    )
