from __future__ import annotations

import json

import numpy as np
import pandas as pd

from source.route1_csbm.artifacts import RunArtifacts
from source.route1_csbm.experiments import (
    _E8_UNCERTAINTY_SEMANTICS_VERSION,
    _load_e8_cluster_nodes,
    _node_iid_graph_value_estimates,
    _select_e8_cluster_trials,
    run_e8,
)
from source.route1_csbm.utils import condition_id


def _e8_test_config() -> dict:
    return {
        "seed": 19,
        "experiments": {
            "E3": {
                "graph_replicas": 4,
                "mask_replicas": 1,
                "membership_units": ["label"],
            },
            "E8": {
                "source_experiment": "E3",
                "metric": "attack_logistic_loss_auc",
                "bootstrap_replicates": 20,
                "coverage_graphs": 2,
                "coverage_repeats": 2,
                "cluster_conditions": 4,
            },
        },
    }


def _write_e3_condition(artifacts: RunArtifacts, graph_replica: int) -> None:
    graph_id = f"graph-{graph_replica}"
    split_id = f"split-{graph_replica}"
    metadata = {
        "experiment": "E3",
        "condition_family": "score_distribution",
        "graph_replica": graph_replica,
        "mask_replica": 0,
        "membership_unit": "label",
        "num_nodes": 8,
    }
    trial = pd.DataFrame(
        [
            {
                **metadata,
                "graph_id": graph_id,
                "split_id": split_id,
                "classifier_variant": "learned",
                "attack_logistic_loss_auc": 0.55 + 0.05 * graph_replica,
            }
        ]
    )
    node = pd.DataFrame(
        {
            **{
                key: [value] * 8
                for key, value in {
                    **metadata,
                    "graph_id": graph_id,
                    "split_id": split_id,
                    "classifier_variant": "learned",
                }.items()
            },
            "block_id": np.repeat(np.arange(4), 2),
            "membership": np.tile([0, 1], 4),
            "logistic_loss": np.linspace(0.9, 0.2, 8),
        }
    )
    artifacts.write_condition(
        "E3",
        f"condition-{graph_replica}",
        {"trial_metrics": trial, "node_records": node},
        metadata,
    )


def test_e8_runs_without_runwide_aggregate_and_resumes_before_source_reads(tmp_path) -> None:
    config = _e8_test_config()
    artifacts = RunArtifacts(tmp_path, config, run_id="e8-loader-test")
    for graph_replica in range(4):
        _write_e3_condition(artifacts, graph_replica)

    def aggregate_must_not_run():
        raise AssertionError("E8 must not build or read the run-wide aggregate")

    artifacts.aggregate = aggregate_must_not_run  # type: ignore[method-assign]
    run_e8(config, artifacts, resume=False, dry_run=False)

    factors = {
        "experiment": "E8",
        "condition_family": "dependence_aware_uncertainty",
        "source_experiment": "E3",
        "metric": "attack_logistic_loss_auc",
    }
    output = artifacts.condition_dir("E8", condition_id(**factors))
    assert (output / "_SUCCESS.json").exists()
    condition_metadata = json.loads((output / "condition.json").read_text())
    assert (
        condition_metadata["uncertainty_semantics_version"]
        == _E8_UNCERTAINTY_SEMANTICS_VERSION
    )
    coverage = pd.read_csv(output / "bootstrap_coverage.csv.gz")
    panels = pd.read_csv(output / "uncertainty_cluster_panels.csv.gz")
    source_audit = pd.read_csv(output / "uncertainty_source_audit.csv.gz")
    assert set(coverage["method"]) == {
        "graph_level",
        "split_as_independent",
        "hierarchical_graph_then_mask",
        "naive_node_iid",
    }
    assert len(coverage) == 8
    assert panels["graph_replica"].nunique() == 4
    assert int(source_audit["loaded_cluster_node_rows"].iloc[0]) == 32

    # Completion/version checking must happen before any source payload is read.
    (
        artifacts.condition_dir("E3", "condition-0") / "trial_metrics.csv.gz"
    ).write_bytes(b"not a gzip stream")
    run_e8(config, artifacts, resume=True, dry_run=False)


def test_e8_cluster_selection_balances_independent_graphs_and_membership_units() -> None:
    trials = pd.DataFrame(
        [
            {
                "graph_replica": graph,
                "mask_replica": mask,
                "membership_unit": unit,
                "split_id": f"{graph}-{unit}-{mask}",
                "_source_condition": f"condition-{graph}-{unit}-{mask}",
            }
            for graph in range(4)
            for unit in ("label", "node")
            for mask in range(2)
        ]
    )
    selected = _select_e8_cluster_trials(trials, 4)
    assert selected["graph_replica"].nunique() == 4
    assert selected["membership_unit"].value_counts().to_dict() == {
        "label": 2,
        "node": 2,
    }
    assert _load_e8_cluster_nodes(_select_e8_cluster_trials(trials, 0)).empty


def test_collapsed_node_iid_bootstrap_preserves_constant_empirical_distribution() -> None:
    estimates = _node_iid_graph_value_estimates(
        np.array([0.7, 0.7]),
        np.array([10_000, 30_000]),
        n_bootstrap=100,
        seed=7,
    )
    np.testing.assert_allclose(estimates, 0.7)
