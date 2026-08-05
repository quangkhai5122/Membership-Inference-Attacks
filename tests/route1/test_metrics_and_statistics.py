from __future__ import annotations

import numpy as np
from scipy import sparse

from source.route1_csbm.metrics import (
    distribution_diagnostics,
    heldout_threshold_metrics,
    permutation_calibrated_ks,
    scalar_attack_metrics,
    weighted_scalar_attack_metrics,
)
from source.route1_csbm.statistics import cluster_bootstrap_metric, graph_blocks


def test_perfect_loss_attack() -> None:
    membership = np.array([1, 1, 1, 0, 0, 0])
    loss = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    result = scalar_attack_metrics(membership, loss, lower_is_member=True)
    assert result["auc"] == 1.0
    assert result["ks_advantage"] == 1.0


def test_distribution_diagnostics_has_profile_strata() -> None:
    rng = np.random.default_rng(2)
    membership = np.repeat([0, 1], 100)
    values = rng.normal(membership * 0.2, 1.0)
    profile = np.linspace(-1, 1, membership.size)
    records = distribution_diagnostics(values, membership, profile)
    assert records[0]["scope"] == "overall"
    assert any(record["scope"] == "profile_stratum" for record in records)


def test_graph_blocks_and_cluster_bootstrap_are_reproducible() -> None:
    n = 40
    row = np.arange(n - 1)
    adjacency = sparse.csr_matrix(
        (np.ones(2 * (n - 1)), (np.r_[row, row + 1], np.r_[row + 1, row])), shape=(n, n)
    )
    blocks_a = graph_blocks(adjacency, 5, seed=3)
    blocks_b = graph_blocks(adjacency, 5, seed=3)
    np.testing.assert_array_equal(blocks_a, blocks_b)
    membership = np.tile([0, 1], n // 2)
    losses = np.linspace(1, 0, n)
    first = cluster_bootstrap_metric(losses, membership, blocks_a, n_bootstrap=50, seed=5)
    second = cluster_bootstrap_metric(losses, membership, blocks_a, n_bootstrap=50, seed=5)
    assert first == second


def test_permutation_calibration_is_reproducible_and_null_centered() -> None:
    rng = np.random.default_rng(31)
    membership = np.tile([0, 1], 80)
    values = rng.normal(size=membership.size)
    strata = np.repeat(np.arange(8), 20)
    first = permutation_calibrated_ks(
        membership, values, strata=strata, n_permutations=49, seed=37
    )
    second = permutation_calibrated_ks(
        membership, values, strata=strata, n_permutations=49, seed=37
    )
    assert first == second
    assert first["ks_bias_corrected"] >= 0.0
    assert 0.0 <= first["permutation_pvalue"] <= 1.0


def test_fast_permutation_ks_matches_scalar_metric_with_tied_scores() -> None:
    membership = np.tile([0, 1, 1, 0], 10)
    values = np.repeat(np.arange(10, dtype=float), 4)
    strata = np.repeat(np.arange(5), 8)
    draws = 29
    seed = 41
    result = permutation_calibrated_ks(
        membership,
        values,
        strata=strata,
        n_permutations=draws,
        seed=seed,
    )

    rng = np.random.default_rng(seed)
    positions = [np.flatnonzero(strata == value) for value in np.unique(strata)]
    brute = []
    for _ in range(draws):
        permuted = membership.copy()
        for selected in positions:
            permuted[selected] = rng.permutation(permuted[selected])
        brute.append(
            scalar_attack_metrics(
                permuted,
                values,
                lower_is_member=True,
            )["ks_advantage"]
        )
    brute = np.asarray(brute)
    assert np.isclose(result["ks_null_mean"], brute.mean())
    assert np.isclose(result["ks_null_q95"], np.quantile(brute, 0.95))
    observed = scalar_attack_metrics(membership, values)["ks_advantage"]
    expected_p = (1 + np.count_nonzero(brute >= observed)) / (draws + 1)
    assert np.isclose(result["permutation_pvalue"], expected_p)


def test_heldout_threshold_never_falls_back_to_nodes() -> None:
    membership = np.tile([0, 1], 20)
    values = np.linspace(1.0, 0.0, membership.size)
    groups = np.repeat(["g0", "g1"], 20)
    result = heldout_threshold_metrics(membership, values, groups, repeats=3)
    assert result["applicable"] is False
    assert result["split_strategy"] == "group_holdout_only_no_fallback"


def test_uniform_weighted_attack_equals_unweighted_attack() -> None:
    membership = np.array([1, 1, 1, 0, 0, 0])
    loss = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    raw = scalar_attack_metrics(membership, loss, lower_is_member=True)
    weights = np.ones(loss.size)
    weighted = weighted_scalar_attack_metrics(
        membership, loss, weights, lower_is_member=True
    )
    assert weighted["auc"] == raw["auc"]
    assert weighted["ks_advantage"] == raw["ks_advantage"]
    np.testing.assert_array_equal(weights, np.ones(loss.size))
