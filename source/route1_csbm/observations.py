from __future__ import annotations

import numpy as np
import pandas as pd

from .graph_ops import GraphOperator
from .models import outputs_from_logits, per_node_outputs
from .types import GraphData, RidgeFit


def observation_bundle(
    graph: GraphData,
    fit: RidgeFit,
    query_design: np.ndarray,
    target: int,
) -> dict[str, float]:
    outputs = per_node_outputs(fit, query_design, graph.y)
    neighbors = graph.adjacency.indices[
        graph.adjacency.indptr[target] : graph.adjacency.indptr[target + 1]
    ]
    if neighbors.size:
        neighbor_logistic_mean = float(outputs["logistic_loss"][neighbors].mean())
        neighbor_logistic_sum = float(outputs["logistic_loss"][neighbors].sum())
        neighbor_squared_mean = float(outputs["squared_loss"][neighbors].mean())
    else:
        neighbor_logistic_mean = 0.0
        neighbor_logistic_sum = 0.0
        neighbor_squared_mean = 0.0
    target_loss = float(outputs["logistic_loss"][target])
    return {
        "margin": float(outputs["margin"][target]),
        "logistic_loss": target_loss,
        "squared_loss": float(outputs["squared_loss"][target]),
        "neighbor_logistic_loss_mean": neighbor_logistic_mean,
        "neighbor_logistic_loss_sum": neighbor_logistic_sum,
        "neighbor_squared_loss_mean": neighbor_squared_mean,
        "composite_sum": -target_loss - neighbor_logistic_mean,
        "correct": float(outputs["correct"][target]),
        "confidence": float(outputs["confidence"][target]),
    }


def neighbor_inference_effects(
    graph: GraphData,
    fit: RidgeFit,
    full_operator: GraphOperator,
) -> pd.DataFrame:
    """Exact one-node query perturbation while keeping model parameters fixed.

    For mean aggregation this explicitly renormalizes every affected neighbor's
    representation. It is therefore not the invalid ``z_u - a_uv x_v`` shortcut.
    """

    base_design = full_operator.aggregate(graph.x)
    base_outputs = per_node_outputs(fit, base_design, graph.y)
    classes = np.unique(graph.y)
    row_nnz = np.diff(full_operator.matrix.indptr).astype(np.float64)
    rows: list[dict[str, float | int]] = []
    for target in range(graph.num_nodes):
        neighbors = graph.adjacency.indices[
            graph.adjacency.indptr[target] : graph.adjacency.indptr[target + 1]
        ]
        if neighbors.size == 0:
            rows.append(
                {
                    "node_id": target,
                    "neighbor_inference_mean": 0.0,
                    "neighbor_inference_sum": 0.0,
                    "neighbor_count": 0,
                }
            )
            continue
        altered = base_design[neighbors].copy()
        if full_operator.aggregation == "sum":
            altered -= graph.x[target]
        else:
            old_degree = row_nnz[neighbors]
            new_degree = old_degree - 1.0
            numerator = old_degree[:, None] * altered - graph.x[target][None, :]
            altered[:] = 0.0
            valid = new_degree > 0
            altered[valid] = numerator[valid] / new_degree[valid, None]
        logits = fit.decision_function(altered)
        changed = outputs_from_logits(logits, graph.y[neighbors], classes=classes)["logistic_loss"]
        delta = changed - base_outputs["logistic_loss"][neighbors]
        rows.append(
            {
                "node_id": target,
                "neighbor_inference_mean": float(delta.mean()),
                "neighbor_inference_sum": float(delta.sum()),
                "neighbor_count": int(neighbors.size),
            }
        )
    return pd.DataFrame(rows)

