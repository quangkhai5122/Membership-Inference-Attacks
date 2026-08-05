from __future__ import annotations

import pandas as pd

from source.route1_csbm.artifacts import RunArtifacts
from source.route1_csbm.experiments import _load_e10_source_nodes


def _node_rows(experiment: str, graph_id: str, count: int = 2) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "experiment": [experiment] * count,
            "graph_id": [graph_id] * count,
            "split_id": [f"{graph_id}-split"] * count,
            "graph_replica": [0] * count,
            "split_replica": [0] * count,
            "membership_unit": ["label"] * count,
            "sampler": ["profile_biased" if experiment == "E7" else "uniform"] * count,
            "query_protocol": ["full_symmetric"] * count,
            "model_family": ["ridge" if experiment == "E7" else "gcn"] * count,
            "lambda": [0.4] * count,
            "avg_degree_target": [8.0] * count,
            "node_id": list(range(count)),
            "membership": [index % 2 for index in range(count)],
            "class_label": [index % 2 for index in range(count)],
            "block_id": list(range(count)),
            "propensity": [0.5] * count,
            "degree": [4.0] * count,
            "Psi": [0.1] * count,
            "logistic_loss": [0.7] * count,
        }
    )


def test_e10_loader_prefilters_condition_artifacts_without_runwide_aggregate(tmp_path) -> None:
    artifacts = RunArtifacts(tmp_path, {"seed": 1}, run_id="e10-loader-test")
    artifacts.write_condition(
        "E7",
        "eligible-e7",
        {"node_records": _node_rows("E7", "e7")},
        {
            "experiment": "E7",
            "sampler": "profile_biased",
            "split_replica": 0,
        },
    )
    artifacts.write_condition(
        "E7",
        "excluded-e7",
        {"node_records": _node_rows("E7", "excluded-e7")},
        {
            "experiment": "E7",
            "sampler": "uniform",
            "split_replica": 0,
        },
    )
    artifacts.write_condition(
        "E11",
        "eligible-e11",
        {"node_records": _node_rows("E11", "e11", count=1)},
        {
            "experiment": "E11",
            "sampler": "uniform",
            "membership_unit": "label",
            "model_family": "gcn",
            "lambda": 0.4,
            "avg_degree_target": 8.0,
            "query_protocol": "full_symmetric",
        },
    )
    artifacts.write_condition(
        "E11",
        "excluded-e11",
        {"node_records": _node_rows("E11", "excluded-e11")},
        {
            "experiment": "E11",
            "sampler": "uniform",
            "membership_unit": "label",
            "model_family": "graphsage",
            "lambda": 0.4,
            "avg_degree_target": 8.0,
            "query_protocol": "full_symmetric",
        },
    )
    # A metadata-rejected condition must never have its payload opened.
    (
        artifacts.condition_dir("E11", "excluded-e11") / "node_records.csv.gz"
    ).write_bytes(b"intentionally not a gzip stream")

    section = {
        "source_experiments": ["E7", "E11"],
        "source_filters": {
            "E7": {"sampler": ["profile_biased"], "split_replica": [0]},
            "E11": {
                "sampler": ["uniform"],
                "membership_unit": ["label"],
                "model_family": ["gcn"],
                "lambda": [0.4],
                "avg_degree_target": [8],
            },
        },
        "primary_protocol_only": True,
        "observations": ["logistic_loss"],
    }
    nodes, audit = _load_e10_source_nodes(
        artifacts,
        section,
        {"oracle_structural": ["Psi", "log_degree"]},
    )

    assert set(nodes["graph_id"]) == {"e7", "e11"}
    assert len(nodes) == 3
    assert not (artifacts.run_dir / "tables" / "node_records.csv.gz").exists()
    assert audit == {
        "completed_source_conditions": 4,
        "metadata_prefiltered_conditions": 2,
        "conditions_with_node_records": 2,
        "selected_conditions": 2,
        "selected_rows": 3,
    }
