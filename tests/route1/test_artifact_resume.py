from __future__ import annotations

import pandas as pd

from source.route1_csbm.artifacts import RunArtifacts


def test_resume_recomputes_only_stale_versioned_condition(tmp_path) -> None:
    artifacts = RunArtifacts(tmp_path, {"seed": 1}, run_id="resume-test")
    experiment = "E2"
    condition = "same-condition-id"
    artifacts.write_condition(
        experiment,
        condition,
        {},
        {"experiment": experiment},
    )
    assert artifacts.is_complete(experiment, condition)
    assert not artifacts.is_complete(
        experiment,
        condition,
        {"propensity_semantics_version": 2},
    )

    artifacts.write_condition(
        experiment,
        condition,
        {},
        {"experiment": experiment, "propensity_semantics_version": 2},
    )
    assert artifacts.is_complete(
        experiment,
        condition,
        {"propensity_semantics_version": 2},
    )


def test_streaming_aggregate_unions_schemas_and_builds_seed_ledger(tmp_path) -> None:
    artifacts = RunArtifacts(tmp_path, {"seed": 1}, run_id="aggregate-test")
    artifacts.write_condition(
        "E1",
        "first",
        {
            "node_records": pd.DataFrame(
                {
                    "experiment": ["E1", "E1"],
                    "graph_id": ["g1", "g1"],
                    "split_id": ["s1", "s1"],
                    "graph_seed": [1, 1],
                    "node_id": [0, 1],
                    "only_first": [1.0, 2.0],
                }
            )
        },
        {"experiment": "E1"},
    )
    artifacts.write_condition(
        "E1",
        "second",
        {
            "node_records": pd.DataFrame(
                {
                    "experiment": ["E1"],
                    "graph_id": ["g2"],
                    "split_id": ["s2"],
                    "graph_seed": [2],
                    "node_id": [0],
                    "only_second": [3.0],
                }
            )
        },
        {"experiment": "E1"},
    )
    outputs = artifacts.aggregate()
    nodes = pd.read_csv(outputs["node_records"])
    ledger = pd.read_csv(outputs["seed_ledger"])
    assert len(nodes) == 3
    assert {"only_first", "only_second"} <= set(nodes.columns)
    assert len(ledger) == 2
