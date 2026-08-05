from __future__ import annotations

import numpy as np

from source.route1_csbm.csbm import (
    CSBMConfig,
    csbm_probabilities,
    degree_preserving_homophily_rewire,
    generate_csbm,
)
from source.route1_csbm.graph_ops import build_operator
from source.route1_csbm.profiles import structural_profiles


def test_finite_n_probabilities_have_target_degree() -> None:
    n, degree, lam = 100, 12.0, -0.4
    p, q = csbm_probabilities(n, degree, lam)
    expected = (n // 2 - 1) * p + (n // 2) * q
    assert np.isclose(expected, degree)


def test_signed_pair_shares_labels_and_features_but_not_edges() -> None:
    common = dict(num_nodes=120, feature_dim=6, avg_degree=10, snr=1.2, seed=7)
    positive = generate_csbm(CSBMConfig(**common, lambda_value=0.5))
    negative = generate_csbm(CSBMConfig(**common, lambda_value=-0.5))
    np.testing.assert_array_equal(positive.y, negative.y)
    np.testing.assert_allclose(positive.x, negative.x)
    assert (positive.adjacency != negative.adjacency).nnz > 0


def test_mean_operator_profiles_are_exact() -> None:
    graph = generate_csbm(CSBMConfig(num_nodes=100, feature_dim=4, avg_degree=8, lambda_value=0.3, seed=11))
    operator = build_operator(graph.adjacency, aggregation="mean")
    frame = structural_profiles(graph, operator)
    degree = np.asarray(graph.adjacency.sum(axis=1)).ravel()
    valid = degree > 0
    np.testing.assert_allclose(frame.loc[valid, "V"], 1.0 / degree[valid])
    rows, cols = graph.adjacency.nonzero()
    signed = graph.y[rows] * graph.y[cols]
    signed_sum = np.bincount(rows, weights=signed, minlength=graph.num_nodes)
    np.testing.assert_allclose(frame.loc[valid, "H"], signed_sum[valid] / degree[valid])


def test_constrained_rewire_preserves_degree_and_global_homophily_count() -> None:
    graph = generate_csbm(CSBMConfig(num_nodes=120, feature_dim=4, avg_degree=10, lambda_value=0.3, seed=19))
    changed = degree_preserving_homophily_rewire(graph, 0.05, seed=23, proposals_per_edge=10, mean_tolerance=0.03)
    np.testing.assert_array_equal(
        np.asarray(graph.adjacency.sum(axis=1)).ravel(),
        np.asarray(changed.adjacency.sum(axis=1)).ravel(),
    )
    u0, v0 = np.triu(graph.adjacency.toarray(), k=1).nonzero()
    u1, v1 = np.triu(changed.adjacency.toarray(), k=1).nonzero()
    assert np.sum(graph.y[u0] == graph.y[v0]) == np.sum(changed.y[u1] == changed.y[v1])

