from __future__ import annotations

import numpy as np
import pandas as pd

from .graph_ops import GraphOperator
from .types import GraphData


def structural_profiles(graph: GraphData, operator: GraphOperator, snr: float | None = None) -> pd.DataFrame:
    """Compute graph-only and label-oracle profiles for an arbitrary linear operator."""

    p = operator.matrix
    row_mass = np.asarray(p.sum(axis=1)).ravel()
    v = np.asarray(p.multiply(p).sum(axis=1)).ravel()
    if np.unique(graph.y).size == 2 and set(np.unique(graph.y)).issubset({-1, 1}):
        h_signed = graph.y.astype(np.float64) * np.asarray(p @ graph.y.astype(np.float64)).ravel()
        same_mass = 0.5 * (row_mass + h_signed)
    else:
        rows, cols = p.nonzero()
        same_weights = p.data * (graph.y[rows] == graph.y[cols])
        same_mass = np.bincount(rows, weights=same_weights, minlength=graph.num_nodes)
        h_signed = 2.0 * same_mass - row_mass
    local_h = np.full(graph.num_nodes, np.nan, dtype=np.float64)
    nonzero = row_mass > 0
    local_h[nonzero] = same_mass[nonzero] / row_mass[nonzero]
    if snr is None:
        if graph.mu is not None and graph.sigma is not None:
            snr = float(np.linalg.norm(graph.mu) / graph.sigma)
        else:
            snr = 1.0
    psi = np.full(graph.num_nodes, np.nan, dtype=np.float64)
    psi[v > 0] = float(snr) * h_signed[v > 0] / np.sqrt(v[v > 0])
    aligned_sign = np.sign(np.nanmean(psi)) or 1.0
    degree = np.diff(p.indptr).astype(np.float64)
    return pd.DataFrame(
        {
            "node_id": np.arange(graph.num_nodes, dtype=np.int64),
            "degree": degree,
            "row_mass": row_mass,
            "H": h_signed,
            "V": v,
            "Psi": psi,
            "Psi_aligned": aligned_sign * psi,
            "local_homophily": local_h,
            "isolate": degree == 0,
        }
    )


def practical_proxy_profiles(graph: GraphData, operator: GraphOperator, predictions: np.ndarray | None = None) -> pd.DataFrame:
    p = operator.matrix
    z = operator.aggregate(graph.x)
    x_norm = np.linalg.norm(graph.x, axis=1)
    z_norm = np.linalg.norm(z, axis=1)
    cosine = np.zeros(graph.num_nodes, dtype=np.float64)
    valid = (x_norm > 0) & (z_norm > 0)
    cosine[valid] = np.sum(graph.x[valid] * z[valid], axis=1) / (x_norm[valid] * z_norm[valid])
    second_moment = np.asarray(p @ np.square(graph.x))
    dispersion = np.maximum(0.0, second_moment - np.square(z)).mean(axis=1)
    frame = pd.DataFrame(
        {
            "node_id": np.arange(graph.num_nodes, dtype=np.int64),
            "proxy_feature_cosine": cosine,
            "proxy_neighbor_feature_dispersion": dispersion,
            "proxy_degree": np.diff(p.indptr).astype(np.float64),
            "proxy_V": np.asarray(p.multiply(p).sum(axis=1)).ravel(),
        }
    )
    if predictions is not None:
        predictions = np.asarray(predictions)
        rows, cols = p.nonzero()
        agreement = np.bincount(
            rows,
            weights=p.data * (predictions[rows] == predictions[cols]),
            minlength=graph.num_nodes,
        )
        mass = np.asarray(p.sum(axis=1)).ravel()
        agreement[mass > 0] /= mass[mass > 0]
        frame["proxy_prediction_agreement"] = agreement
    return frame


def profile_concentration_metrics(frame: pd.DataFrame, lambda_value: float, avg_degree: float, snr: float) -> dict[str, float]:
    valid = ~frame["isolate"].to_numpy(bool)
    h_error = np.abs(frame.loc[valid, "H"].to_numpy() - lambda_value)
    v_error = np.abs(avg_degree * frame.loc[valid, "V"].to_numpy() - 1.0)
    psi_scaled = frame.loc[valid, "Psi"].to_numpy() / max(snr * np.sqrt(avg_degree), 1e-12)
    psi_error = np.abs(psi_scaled - lambda_value)

    def summarize(prefix: str, values: np.ndarray) -> dict[str, float]:
        if values.size == 0:
            return {f"{prefix}_{name}": float("nan") for name in ("mean", "rmse", "p90", "p95", "p99", "max")}
        return {
            f"{prefix}_mean": float(values.mean()),
            f"{prefix}_rmse": float(np.sqrt(np.mean(np.square(values)))),
            f"{prefix}_p90": float(np.quantile(values, 0.90)),
            f"{prefix}_p95": float(np.quantile(values, 0.95)),
            f"{prefix}_p99": float(np.quantile(values, 0.99)),
            f"{prefix}_max": float(values.max()),
        }

    return {
        **summarize("H_error", h_error),
        **summarize("DV_error", v_error),
        **summarize("Psi_scaled_error", psi_error),
        "isolate_rate": float(frame["isolate"].mean()),
    }

