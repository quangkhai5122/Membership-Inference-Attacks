from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.analyze_route1_results import (
    _index_node_conditions,
    _load_e3_analysis_nodes,
    _stream_grouped_shadow_attacks,
    architecture_transfer_gates,
    e4_remainder_gates,
    grouped_shadow_attacks,
    signed_lambda_gates,
)
from source.route1_csbm.artifacts import RunArtifacts
from source.route1_csbm.csbm import (
    CSBMConfig,
    degree_preserving_homophily_rewire_path,
    generate_csbm,
)
from source.route1_csbm.graph_ops import propagation_spectrum


def test_e4_reports_cancellation_safe_full_channel_remainder() -> None:
    rows = []
    for graph_replica in range(3):
        for target in range(2):
            rows.append(
                {
                    "query_protocol": "full_symmetric",
                    "graph_replica": graph_replica,
                    "num_nodes": 100,
                    "avg_degree_target": 8,
                    "ridge_eta": 0.1,
                    "membership_unit": "node",
                    "aggregation": "mean",
                    "node_id": target,
                    "direct_exact_squared_loss": 1.0,
                    "graph_exact_squared_loss": -1.0,
                    "query_exact_squared_loss": 0.5,
                    "total_exact_squared_loss": 0.6,
                    "direct_if_squared_loss": 0.95,
                    "graph_if_squared_loss": -0.95,
                    "influence_remainder_squared_loss": 0.1,
                    "all_channel_l1_squared_loss": 2.5,
                }
            )
    gates = e4_remainder_gates(
        pd.DataFrame(rows),
        {
            "min_independent_graphs": 3,
            "bootstrap_replicates": 50,
            "e4_remainder_tolerance": 0.25,
        },
    )
    full = gates.query("estimand_name == 'full_channel_remainder'").iloc[0]
    assert np.isclose(full["estimate"], 0.04)
    assert full["n_graphs"] == 3
    assert full["n_targets"] == 6


def test_propagation_spectrum_is_deterministic() -> None:
    graph = generate_csbm(
        CSBMConfig(num_nodes=48, feature_dim=4, avg_degree=6, seed=109)
    )
    first = propagation_spectrum(graph.adjacency, rank=4, aggregation="mean")
    second = propagation_spectrum(graph.adjacency, rank=4, aggregation="mean")
    np.testing.assert_allclose(first, second, rtol=1e-10, atol=1e-10)


def test_signed_lambda_factorial_cells_do_not_pool_num_nodes() -> None:
    rows = []
    for graph_replica in range(3):
        for num_nodes, negative, positive in (
            (100, 1.0, 1.0),
            (200, -1.0, 1.0),
        ):
            for value, effect in ((-0.4, negative), (0.4, positive)):
                rows.append(
                    {
                        "experiment": "E1",
                        "pair_id": f"{graph_replica}-{num_nodes}",
                        "graph_replica": graph_replica,
                        "split_replica": 0,
                        "abs_lambda": 0.4,
                        "lambda": value,
                        "avg_degree_target": 8,
                        "num_nodes": num_nodes,
                        "membership_unit": "node",
                        "classifier_variant": "learned",
                        "neighbor_inference_membership_gap": effect,
                    }
                )
    _, gates = signed_lambda_gates(
        pd.DataFrame(rows),
        {
            "min_independent_graphs": 3,
            "bootstrap_replicates": 50,
            "sesoi_absolute_effect": 1e-6,
            "parity_margin": 0.1,
        },
    )
    assert set(gates["num_nodes"]) == {100, 200}
    assert len(gates) == 2


def test_primary_grouped_attack_has_no_node_fallback() -> None:
    rows = []
    for graph, membership in (("g0", 1), ("g1", 0), ("g2", 0), ("g3", 0)):
        for node in range(5):
            rows.append(
                {
                    "experiment": "E3",
                    "graph_id": graph,
                    "membership": membership,
                    "logistic_loss": float(node),
                    "query_protocol": "full_symmetric",
                }
            )
    assert grouped_shadow_attacks(pd.DataFrame(rows), repeats=2).empty


def test_condition_streamed_grouped_attacks_match_legacy_heterogeneous_union(
    tmp_path,
) -> None:
    artifacts = RunArtifacts(tmp_path, {"seed": 1}, run_id="analysis-stream-test")
    frames: list[pd.DataFrame] = []
    for experiment in ("E3", "E11"):
        for graph_replica in range(4):
            membership = np.tile([0, 1], 10)
            values: dict[str, object] = {
                "experiment": experiment,
                "membership_unit": "label",
                "sampler": "uniform",
                "query_protocol": "full_symmetric",
                "lambda": 0.4,
                "avg_degree_target": 8.0,
                "num_nodes": 20,
                "graph_id": f"{experiment}-graph-{graph_replica}",
                "membership": membership,
                "logistic_loss": 0.8 - 0.3 * membership + np.linspace(0, 0.05, 20),
            }
            if experiment == "E3":
                values["classifier_variant"] = "learned"
            else:
                values["model_family"] = "gcn"
            frame = pd.DataFrame(values)
            frames.append(frame)
            artifacts.write_condition(
                experiment,
                f"condition-{graph_replica}",
                {"node_records": frame},
                {"experiment": experiment, "graph_replica": graph_replica},
            )

    # Neither an invalid aggregate nor an incomplete orphan may be inspected.
    table_dir = artifacts.run_dir / "tables"
    table_dir.mkdir(parents=True)
    (table_dir / "node_records.csv.gz").write_bytes(b"not a gzip stream")
    orphan = artifacts.condition_dir("E3", "orphan")
    orphan.mkdir(parents=True)
    frames[0].to_csv(orphan / "node_records.csv.gz", index=False, compression="gzip")

    node_index, available = _index_node_conditions(artifacts.run_dir)
    streamed, audit = _stream_grouped_shadow_attacks(
        node_index,
        available,
        repeats=1,
    )
    legacy = grouped_shadow_attacks(
        pd.concat(frames, ignore_index=True, sort=False),
        repeats=1,
    )
    sort_columns = ["experiment", "attack_set"]
    pd.testing.assert_frame_equal(
        streamed.sort_values(sort_columns).reset_index(drop=True),
        legacy.sort_values(sort_columns).reset_index(drop=True),
        check_dtype=False,
        rtol=1e-12,
        atol=1e-12,
    )
    assert len(node_index) == 8
    assert len(audit) == 2
    assert audit["node_rows"].sum() == 160
    e3 = _load_e3_analysis_nodes(node_index, available)
    assert len(e3) == 80
    assert set(e3["experiment"].astype(str)) == {"E3"}


def test_rewire_path_is_nested_and_has_unique_provenance() -> None:
    graph = generate_csbm(
        CSBMConfig(num_nodes=80, feature_dim=4, avg_degree=8, lambda_value=0.3, seed=113)
    )
    path = degree_preserving_homophily_rewire_path(
        graph, [0.01, 0.03], seed=127, proposals_per_edge=20
    )
    small, large = path[0.01], path[0.03]
    assert small.graph_id != large.graph_id
    assert "seed-127" in small.graph_id
    assert small.metadata["rewire_accepted"] <= large.metadata["rewire_accepted"]
    np.testing.assert_array_equal(
        np.asarray(graph.adjacency.sum(axis=1)).ravel(),
        np.asarray(large.adjacency.sum(axis=1)).ravel(),
    )


def test_e11_gate_requires_audited_strict_determinism() -> None:
    trials = pd.DataFrame(
        {
            "experiment": ["E11", "E11"],
            "graph_replica": [0, 1],
            "membership_unit": ["label", "label"],
            "sampler": ["uniform", "uniform"],
            "lambda": [0.4, 0.4],
            "avg_degree_target": [8, 8],
            "num_nodes": [100, 100],
            "model_family": ["gcn", "gcn"],
            "attack_logistic_loss_auc": [0.6, 0.62],
            "nonmember_accuracy": [0.7, 0.72],
            "device": ["cuda", "cuda"],
            "determinism_policy": ["strict", "strict"],
            "deterministic_algorithms_enabled": [True, True],
            "deterministic_algorithms_warn_only": [False, False],
            "cublas_workspace_config": [":4096:8", ":4096:8"],
        }
    )
    _, gates = architecture_transfer_gates(
        trials,
        {
            "min_independent_graphs": 2,
            "bootstrap_replicates": 50,
            "e11_utility_threshold": 0.55,
        },
    )
    decision = gates.loc[
        gates["check_id"] == "E11_determinism_runtime", "decision"
    ].iloc[0]
    assert decision == "SUPPORTED_STRICT_DETERMINISM"
