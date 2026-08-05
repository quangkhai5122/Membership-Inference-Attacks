from __future__ import annotations

from dataclasses import replace

import numpy as np

from source.route1_csbm.csbm import CSBMConfig, generate_csbm
from source.route1_csbm.engine import evaluate_graph_condition, make_membership


def test_condition_engine_emits_all_primary_tables() -> None:
    graph = generate_csbm(
        CSBMConfig(
            num_nodes=48,
            feature_dim=4,
            avg_degree=6,
            lambda_value=0.3,
            seed=101,
        )
    )
    membership = make_membership(
        graph,
        sampler="snowball",
        unit="label",
        train_ratio=0.5,
        split_seed=103,
        bias_strength=1.0,
    )
    tables = evaluate_graph_condition(
        graph,
        membership,
        ridge=0.1,
        query_protocol="full_symmetric",
        aggregation="mean",
        include_self=False,
        condition_metadata={"experiment": "TEST", "graph_replica": 0},
        attack_seed=107,
        attack_repeats=1,
        bootstrap_blocks=4,
    )
    assert {"node_records", "trial_metrics", "diagnostics", "scientific_checks"} <= set(tables)
    assert len(tables["node_records"]) == graph.num_nodes
    trial = tables["trial_metrics"].iloc[0]
    assert trial["margin_logistic_ks_invariance_error"] <= 1e-12
    assert "attack_permuted_membership_null_logistic_loss_auc" in tables["trial_metrics"]
    assert "attack_propensity_auc" not in tables["trial_metrics"]
    assert "propensity_brier" not in tables["trial_metrics"]


def test_multiclass_log_odds_margin_preserves_loss_ks_identity() -> None:
    binary_graph = generate_csbm(
        CSBMConfig(
            num_nodes=30,
            feature_dim=3,
            avg_degree=5,
            lambda_value=0.2,
            seed=211,
        )
    )
    graph = replace(
        binary_graph,
        y=(np.arange(binary_graph.num_nodes) % 3).astype(np.int64),
        graph_id="test-multiclass",
        mu=None,
        sigma=None,
    )
    membership = make_membership(
        graph,
        sampler="uniform",
        unit="label",
        train_ratio=0.5,
        split_seed=223,
        bias_strength=1.0,
    )
    tables = evaluate_graph_condition(
        graph,
        membership,
        ridge=0.1,
        query_protocol="full_symmetric",
        aggregation="mean",
        include_self=False,
        condition_metadata={
            "experiment": "TEST",
            "label_mode": "multiclass",
            "num_classes": 3,
        },
        attack_seed=227,
        attack_repeats=1,
        bootstrap_blocks=3,
    )
    trial = tables["trial_metrics"].iloc[0]
    assert trial["margin_logistic_ks_invariance_error"] <= 1e-12
    assert trial["margin_logistic_ks_applicability"] == "applicable_exact_bijection"
    assert trial["margin_definition"] == "multiclass_log_odds"
    check = tables["scientific_checks"].query(
        "check_id == 'logistic_margin_monotone_ks'"
    ).iloc[0]
    assert check["decision"] == "SUPPORTED"
