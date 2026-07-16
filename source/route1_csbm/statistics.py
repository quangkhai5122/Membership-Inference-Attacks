"""Dependence-aware resampling utilities for Route-1 experiments."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
import heapq
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


def _adjacency_lists(adjacency: Any) -> list[np.ndarray]:
    """Convert a NetworkX-like graph or square adjacency matrix to neighbors."""

    # NetworkX is intentionally optional.  Duck typing avoids importing it for
    # the synthetic sparse-matrix path.
    if hasattr(adjacency, "neighbors") and hasattr(adjacency, "nodes"):
        nodes = list(adjacency.nodes)
        index = {node: position for position, node in enumerate(nodes)}
        neighbors: list[np.ndarray] = []
        for node in nodes:
            indices = sorted(
                {index[other] for other in adjacency.neighbors(node) if other != node}
            )
            neighbors.append(np.asarray(indices, dtype=np.int64))
        return neighbors

    if sparse.issparse(adjacency):
        matrix = sparse.csr_matrix(adjacency)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("adjacency must be a square matrix")
        matrix = matrix.maximum(matrix.T).tocsr()
        diagonal = matrix.diagonal()
        if np.any(diagonal != 0):
            matrix = (matrix - sparse.diags(diagonal)).tocsr()
        matrix.eliminate_zeros()
        matrix.sort_indices()
        return [
            matrix.indices[matrix.indptr[node] : matrix.indptr[node + 1]].astype(
                np.int64, copy=True
            )
            for node in range(matrix.shape[0])
        ]

    matrix = np.asarray(adjacency)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("adjacency must be a square matrix or NetworkX-like graph")
    undirected = np.logical_or(matrix != 0, matrix.T != 0)
    np.fill_diagonal(undirected, False)
    return [np.flatnonzero(undirected[node]).astype(np.int64) for node in range(matrix.shape[0])]


def _update_distances(
    neighbors: list[np.ndarray],
    source: int,
    distances: np.ndarray,
) -> None:
    """Update distance to a growing set of sources with one BFS."""

    local = np.full(len(neighbors), -1, dtype=np.int64)
    local[source] = 0
    queue: deque[int] = deque([source])
    while queue:
        node = queue.popleft()
        distance = local[node]
        if distance < distances[node]:
            distances[node] = distance
        # Once the new-source distance is no better, descendants can still be
        # better through another branch, so they are not pruned here.
        for other in neighbors[node]:
            other = int(other)
            if local[other] < 0:
                local[other] = distance + 1
                queue.append(other)


def _farthest_seeds(neighbors: list[np.ndarray], count: int, seed: int) -> list[int]:
    """Choose graph-dispersed seeds; random ranks make ties reproducible."""

    n_nodes = len(neighbors)
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_nodes)
    rank = np.empty(n_nodes, dtype=np.int64)
    rank[permutation] = np.arange(n_nodes)

    selected = [int(permutation[0])]
    distances = np.full(n_nodes, np.inf)
    _update_distances(neighbors, selected[0], distances)
    while len(selected) < count:
        available = np.ones(n_nodes, dtype=bool)
        available[selected] = False
        candidates = np.flatnonzero(available)
        candidate_distances = distances[candidates]
        if np.any(np.isinf(candidate_distances)):
            candidates = candidates[np.isinf(candidate_distances)]
        else:
            candidates = candidates[candidate_distances == np.max(candidate_distances)]
        next_seed = int(candidates[np.argmin(rank[candidates])])
        selected.append(next_seed)
        _update_distances(neighbors, next_seed, distances)
    return selected


def graph_blocks(adjacency: Any, n_blocks: int, seed: int = 0) -> np.ndarray:
    """Partition graph nodes into deterministic, spatially coherent blocks.

    Farthest graph seeds are followed by a multi-source BFS.  On a connected
    graph, each returned block is connected to its seed.  If the graph has more
    connected components than requested blocks, strict connectedness is
    impossible; unseeded components are assigned wholesale to the currently
    smallest block.  The labels correspond to matrix row order (or NetworkX
    node iteration order).
    """

    neighbors = _adjacency_lists(adjacency)
    n_nodes = len(neighbors)
    if n_nodes == 0:
        if n_blocks not in (0, 1):
            raise ValueError("an empty graph cannot be divided into multiple blocks")
        return np.empty(0, dtype=np.int64)
    if int(n_blocks) != n_blocks or not 1 <= int(n_blocks) <= n_nodes:
        raise ValueError("n_blocks must be an integer between 1 and the number of nodes")
    n_blocks = int(n_blocks)

    seeds = _farthest_seeds(neighbors, n_blocks, int(seed))
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_nodes)
    node_rank = np.empty(n_nodes, dtype=np.int64)
    node_rank[permutation] = np.arange(n_nodes)

    labels = np.full(n_nodes, -1, dtype=np.int64)
    heap: list[tuple[int, int, int, int]] = []
    for block, node in enumerate(seeds):
        heapq.heappush(heap, (0, block, int(node_rank[node]), node))

    while heap:
        distance, block, _, node = heapq.heappop(heap)
        if labels[node] >= 0:
            continue
        labels[node] = block
        for other in neighbors[node]:
            other = int(other)
            if labels[other] < 0:
                heapq.heappush(
                    heap,
                    (distance + 1, block, int(node_rank[other]), other),
                )

    # This branch is needed only when the number of components exceeds the
    # number of seeds.  Add each unseeded component intact rather than randomly
    # scattering its nodes across bootstrap blocks.
    block_sizes = np.bincount(labels[labels >= 0], minlength=n_blocks)
    while np.any(labels < 0):
        unassigned = np.flatnonzero(labels < 0)
        start = int(unassigned[np.argmin(node_rank[unassigned])])
        block = int(np.argmin(block_sizes))
        queue: deque[int] = deque([start])
        labels[start] = block
        component_size = 0
        while queue:
            node = queue.popleft()
            component_size += 1
            for other in neighbors[node]:
                other = int(other)
                if labels[other] < 0:
                    labels[other] = block
                    queue.append(other)
        block_sizes[block] += component_size

    return labels


def _extract_metric(result: Any, metric_key: str | None) -> float:
    if isinstance(result, Mapping):
        if metric_key is None:
            if len(result) != 1:
                raise ValueError("metric_key is required when metric_fn returns multiple metrics")
            value = next(iter(result.values()))
        else:
            if metric_key not in result:
                raise KeyError(f"metric_fn result does not contain {metric_key!r}")
            value = result[metric_key]
    else:
        value = result
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError("metric_fn returned a non-finite value")
    return scalar


def cluster_bootstrap_metric(
    values: Any,
    membership: Any,
    clusters: Any,
    metric_fn: Callable[[np.ndarray, np.ndarray], Any] | None = None,
    *,
    metric_key: str | None = "auc",
    lower_is_member: bool = True,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict[str, float | int | str]:
    """Percentile cluster-bootstrap CI for a scalar attack metric.

    ``metric_fn`` is called as ``metric_fn(membership, values)``.  It may return
    either a scalar or a mapping selected by ``metric_key``.  If omitted, the
    module's :func:`scalar_attack_metrics` is used.  Whole blocks are sampled
    with replacement, preserving all within-block dependence.
    """

    observations = np.asarray(values).reshape(-1)
    labels = np.asarray(membership).reshape(-1)
    cluster_ids = np.asarray(clusters).reshape(-1)
    if not (observations.size == labels.size == cluster_ids.size):
        raise ValueError("values, membership, and clusters must have the same length")
    if int(n_bootstrap) != n_bootstrap or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")

    if metric_fn is None:
        try:
            from .metrics import scalar_attack_metrics
        except ImportError:  # pragma: no cover - supports direct script imports
            from metrics import scalar_attack_metrics  # type: ignore

        def metric_fn(member: np.ndarray, value: np.ndarray) -> Any:
            return scalar_attack_metrics(member, value, lower_is_member=lower_is_member)

    # repr coding tolerates heterogeneous or missing cluster labels while
    # keeping all equal original identifiers together in normal use.
    encoded = np.asarray([repr(item) for item in cluster_ids], dtype=str)
    unique_clusters, inverse = np.unique(encoded, return_inverse=True)
    n_clusters = unique_clusters.size
    if n_clusters < 2:
        raise ValueError("cluster bootstrap requires at least two distinct clusters")
    cluster_indices = [np.flatnonzero(inverse == group) for group in range(n_clusters)]

    point = _extract_metric(metric_fn(labels, observations), metric_key)
    rng = np.random.default_rng(seed)
    bootstrap: list[float] = []
    for _ in range(int(n_bootstrap)):
        sampled_groups = rng.integers(0, n_clusters, size=n_clusters)
        sampled_indices = np.concatenate([cluster_indices[group] for group in sampled_groups])
        try:
            estimate = _extract_metric(
                metric_fn(labels[sampled_indices], observations[sampled_indices]),
                metric_key,
            )
        except (ValueError, KeyError, FloatingPointError, ZeroDivisionError):
            # A resample can occasionally contain just one membership class.
            continue
        bootstrap.append(estimate)

    minimum_valid = max(20, int(np.ceil(0.5 * n_bootstrap)))
    if len(bootstrap) < minimum_valid:
        raise RuntimeError(
            f"only {len(bootstrap)} of {n_bootstrap} bootstrap replicates were valid"
        )
    samples = np.asarray(bootstrap, dtype=float)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, (alpha, 1.0 - alpha))
    return {
        "metric": metric_key if metric_key is not None else "custom",
        "estimate": point,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "standard_error": float(np.std(samples, ddof=1)),
        "bootstrap_bias": float(np.mean(samples) - point),
        "confidence": float(confidence),
        "n_clusters": int(n_clusters),
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_valid": int(samples.size),
    }


def _column_list(columns: str | Sequence[str] | None, name: str) -> list[str]:
    if columns is None:
        return []
    if isinstance(columns, str):
        return [columns]
    result = list(columns)
    if not all(isinstance(column, str) for column in result):
        raise TypeError(f"{name} must contain column names")
    return result


def _mean_ci(
    values: np.ndarray,
    n_bootstrap: int,
    confidence: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, int]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (float("nan"),) * 4 + (0,)
    estimate = float(np.mean(values))
    if values.size == 1:
        return estimate, estimate, estimate, 0.0, 1
    draw = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    bootstrap = np.mean(values[draw], axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(bootstrap, (alpha, 1.0 - alpha))
    return (
        estimate,
        float(lower),
        float(upper),
        float(np.std(bootstrap, ddof=1)),
        int(values.size),
    )


def paired_replicate_bootstrap(
    frame: pd.DataFrame,
    value_columns: str | Sequence[str],
    *,
    pair_columns: str | Sequence[str],
    group_columns: str | Sequence[str] | None = None,
    condition_column: str | None = None,
    baseline: Any = None,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> pd.DataFrame:
    """Bootstrap independent replicates while preserving paired conditions.

    Rows are first averaged within ``pair_columns`` (for example graph seed and
    split seed), preventing prolific node-level rows from masquerading as
    independent data.  With ``condition_column``, the output contains both
    condition means and paired mean differences.  If ``baseline`` is omitted,
    every pair of condition levels is contrasted; otherwise each non-baseline
    level is compared as ``level - baseline``.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    values = _column_list(value_columns, "value_columns")
    pairs = _column_list(pair_columns, "pair_columns")
    groups = _column_list(group_columns, "group_columns")
    if not values:
        raise ValueError("at least one value column is required")
    if not pairs:
        raise ValueError("at least one pair column is required")
    if int(n_bootstrap) != n_bootstrap or n_bootstrap < 1:
        raise ValueError("n_bootstrap must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    required = groups + pairs + values + ([condition_column] if condition_column else [])
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"frame is missing columns: {missing}")

    keys = groups + pairs + ([condition_column] if condition_column else [])
    replicate_frame = (
        frame[keys + values]
        .groupby(keys, dropna=False, observed=True, as_index=False)[values]
        .mean()
    )
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []

    if groups:
        grouper: Any = groups[0] if len(groups) == 1 else groups
        grouped = replicate_frame.groupby(grouper, dropna=False, observed=True, sort=True)
    else:
        grouped = [((), replicate_frame)]

    for group_key, subset in grouped:
        if groups:
            group_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
            group_data = dict(zip(groups, group_tuple))
        else:
            group_data = {}

        for value_column in values:
            if condition_column is None:
                estimate, lower, upper, standard_error, n_pairs = _mean_ci(
                    subset[value_column].to_numpy(float),
                    int(n_bootstrap),
                    confidence,
                    rng,
                )
                rows.append(
                    {
                        **group_data,
                        "metric": value_column,
                        "estimand": "mean",
                        "condition": None,
                        "reference": None,
                        "estimate": estimate,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "standard_error": standard_error,
                        "n_pairs": n_pairs,
                        "confidence": confidence,
                        "n_bootstrap": int(n_bootstrap),
                    }
                )
                continue

            levels = sorted(subset[condition_column].drop_duplicates().tolist(), key=repr)
            for level in levels:
                sample = subset.loc[subset[condition_column] == level, value_column].to_numpy(float)
                estimate, lower, upper, standard_error, n_pairs = _mean_ci(
                    sample, int(n_bootstrap), confidence, rng
                )
                rows.append(
                    {
                        **group_data,
                        "metric": value_column,
                        "estimand": "condition_mean",
                        "condition": level,
                        "reference": None,
                        "estimate": estimate,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "standard_error": standard_error,
                        "n_pairs": n_pairs,
                        "confidence": confidence,
                        "n_bootstrap": int(n_bootstrap),
                    }
                )

            if baseline is not None and not any(level == baseline for level in levels):
                raise ValueError(f"baseline {baseline!r} is absent from group {group_data}")
            if baseline is None:
                contrasts = [
                    (levels[right], levels[left])
                    for left in range(len(levels))
                    for right in range(left + 1, len(levels))
                ]
            else:
                contrasts = [(level, baseline) for level in levels if level != baseline]

            index_columns: str | list[str] = pairs[0] if len(pairs) == 1 else pairs
            wide = subset.pivot(index=index_columns, columns=condition_column, values=value_column)
            for condition, reference in contrasts:
                if condition not in wide.columns or reference not in wide.columns:
                    continue
                paired = wide[[condition, reference]].dropna()
                differences = (
                    paired[condition].to_numpy(float) - paired[reference].to_numpy(float)
                )
                estimate, lower, upper, standard_error, n_pairs = _mean_ci(
                    differences, int(n_bootstrap), confidence, rng
                )
                rows.append(
                    {
                        **group_data,
                        "metric": value_column,
                        "estimand": "paired_difference",
                        "condition": condition,
                        "reference": reference,
                        "estimate": estimate,
                        "ci_lower": lower,
                        "ci_upper": upper,
                        "standard_error": standard_error,
                        "n_pairs": n_pairs,
                        "confidence": confidence,
                        "n_bootstrap": int(n_bootstrap),
                    }
                )

    return pd.DataFrame(rows)


__all__ = [
    "graph_blocks",
    "cluster_bootstrap_metric",
    "paired_replicate_bootstrap",
]
