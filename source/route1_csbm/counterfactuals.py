from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .graph_ops import build_operator, operator_for_protocol
from .models import encode_targets, fit_ridge, fixed_design_loo_coefficients
from .observations import observation_bundle
from .types import GraphData, MembershipDesign, RidgeFit


OBSERVATIONS = (
    "margin",
    "logistic_loss",
    "squared_loss",
    "neighbor_logistic_loss_mean",
    "neighbor_logistic_loss_sum",
    "neighbor_squared_loss_mean",
    "composite_sum",
)


def _score_differences(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {name: float(left[name] - right[name]) for name in OBSERVATIONS}


def _with_coef(fit: RidgeFit, coef: np.ndarray) -> RidgeFit:
    return replace(fit, coef=np.asarray(coef, dtype=np.float64))


def _graph_first_order_coef(
    row_fit: RidgeFit,
    node_design: np.ndarray,
    y: np.ndarray,
    node_mask: np.ndarray,
) -> np.ndarray:
    encoded, _ = encode_targets(y)
    nodes = np.flatnonzero(node_mask)
    x_node = node_design[nodes]
    target = encoded[nodes]
    gram_node = x_node.T @ x_node + row_fit.ridge * row_fit.objective_scale * np.eye(x_node.shape[1])
    rhs_node = x_node.T @ target
    gradient = gram_node @ row_fit.coef - rhs_node
    return row_fit.coef - row_fit.gram_inverse @ gradient


def decompose_target(
    graph: GraphData,
    membership: MembershipDesign,
    target: int,
    *,
    ridge: float,
    query_protocol: str = "full_symmetric",
    aggregation: str = "mean",
    include_self: bool = False,
) -> dict[str, float | int | str]:
    """Exact row-deletion / graph-training / query telescoping decomposition."""

    member_mask = membership.member_mask.copy()
    if not member_mask[target]:
        raise ValueError("Counterfactual target must be a member in the base world")
    without = member_mask.copy()
    without[target] = False
    base_train_operator = build_operator(
        graph.adjacency,
        active_mask=None if membership.unit == "label" else member_mask,
        aggregation=aggregation,
        include_self=include_self,
    )
    base_design = base_train_operator.aggregate(graph.x)
    objective_scale = int(member_mask.sum())
    base_fit = fit_ridge(base_design, graph.y, member_mask, ridge, objective_scale=objective_scale)
    row_fit = fit_ridge(base_design, graph.y, without, ridge, objective_scale=objective_scale)

    if membership.unit == "node":
        node_train_operator = build_operator(
            graph.adjacency,
            active_mask=without,
            aggregation=aggregation,
            include_self=include_self,
        )
        node_design = node_train_operator.aggregate(graph.x)
    else:
        node_design = base_design
    node_fit = fit_ridge(node_design, graph.y, without, ridge, objective_scale=objective_scale)

    q_plus_operator = operator_for_protocol(
        graph.adjacency,
        member_mask,
        query_protocol,
        "member",
        aggregation=aggregation,
        include_self=include_self,
    )
    q_minus_operator = operator_for_protocol(
        graph.adjacency,
        without,
        query_protocol,
        "nonmember",
        aggregation=aggregation,
        include_self=include_self,
    )
    q_plus = q_plus_operator.aggregate(graph.x)
    q_minus = q_minus_operator.aggregate(graph.x)

    score_base = observation_bundle(graph, base_fit, q_plus, target)
    score_row = observation_bundle(graph, row_fit, q_plus, target)
    score_node_plus = observation_bundle(graph, node_fit, q_plus, target)
    score_node_minus = observation_bundle(graph, node_fit, q_minus, target)
    direct = _score_differences(score_base, score_row)
    graph_training = _score_differences(score_row, score_node_plus)
    query = _score_differences(score_node_plus, score_node_minus)
    total = _score_differences(score_base, score_node_minus)

    train_position = int(np.flatnonzero(base_fit.train_nodes == target)[0])
    direct_if_fit = _with_coef(base_fit, fixed_design_loo_coefficients(base_fit, train_position, first_order=True))
    direct_sherman_fit = _with_coef(base_fit, fixed_design_loo_coefficients(base_fit, train_position, first_order=False))
    graph_if_fit = _with_coef(row_fit, _graph_first_order_coef(row_fit, node_design, graph.y, without))
    score_direct_if = observation_bundle(graph, direct_if_fit, q_plus, target)
    score_graph_if = observation_bundle(graph, graph_if_fit, q_plus, target)
    direct_if = _score_differences(score_base, score_direct_if)
    graph_if = _score_differences(score_row, score_graph_if)

    x_target = base_design[target]
    encoded, _ = encode_targets(graph.y)
    residual_in = np.asarray(encoded[target] - x_target @ base_fit.coef)
    residual_loo = np.asarray(encoded[target] - x_target @ row_fit.coef)
    leverage = float(x_target @ base_fit.gram_inverse @ x_target)
    expected_loo = residual_in / max(1.0 - leverage, 1e-12)

    result: dict[str, float | int | str] = {
        "node_id": int(target),
        "membership_unit": membership.unit,
        "ridge_counterfactual_normalization": "fixed_base_sample_count",
        "sampler": membership.sampler,
        "query_protocol": query_protocol,
        "aggregation": aggregation,
        "leverage": leverage,
        "loo_identity_error": float(np.max(np.abs(residual_loo - expected_loo))),
        "sherman_coef_error": float(np.linalg.norm(direct_sherman_fit.coef - row_fit.coef)),
    }
    for name in OBSERVATIONS:
        exact_remainder = total[name] - direct[name] - graph_training[name] - query[name]
        influence_remainder = total[name] - direct_if[name] - graph_if[name] - query[name]
        direct_if_error = abs(direct[name] - direct_if[name])
        graph_if_error = abs(graph_training[name] - graph_if[name])
        training_channel_l1 = abs(direct[name]) + abs(graph_training[name])
        all_channel_l1 = training_channel_l1 + abs(query[name])
        approximation_error_l1 = direct_if_error + graph_if_error
        training_ratio = (
            approximation_error_l1 / training_channel_l1
            if training_channel_l1 > 1e-12
            else float("nan")
        )
        all_ratio = (
            abs(influence_remainder) / all_channel_l1
            if all_channel_l1 > 1e-12
            else float("nan")
        )
        result.update(
            {
                f"base_{name}": score_base[name],
                f"direct_exact_{name}": direct[name],
                f"graph_exact_{name}": graph_training[name],
                f"query_exact_{name}": query[name],
                f"total_exact_{name}": total[name],
                f"telescoping_error_{name}": exact_remainder,
                f"direct_if_{name}": direct_if[name],
                f"graph_if_{name}": graph_if[name],
                f"influence_remainder_{name}": influence_remainder,
                f"direct_if_error_{name}": direct_if_error,
                f"graph_if_error_{name}": graph_if_error,
                f"training_channel_l1_{name}": training_channel_l1,
                f"all_channel_l1_{name}": all_channel_l1,
                f"approximation_error_l1_{name}": approximation_error_l1,
                f"remainder_over_training_channel_l1_{name}": training_ratio,
                f"signed_remainder_over_all_channel_l1_{name}": (
                    influence_remainder / all_channel_l1
                    if all_channel_l1 > 1e-12
                    else float("nan")
                ),
                f"absolute_remainder_over_all_channel_l1_{name}": all_ratio,
                f"remainder_denominator_valid_{name}": bool(training_channel_l1 > 1e-12),
            }
        )
    return result


def choose_audit_targets(
    member_mask: np.ndarray,
    profile: np.ndarray,
    max_targets: int,
    seed: int,
) -> np.ndarray:
    candidates = np.flatnonzero(member_mask & np.isfinite(profile))
    if candidates.size <= max_targets:
        return candidates
    rng = np.random.default_rng(seed)
    quantiles = pd.qcut(profile[candidates], q=min(10, candidates.size), labels=False, duplicates="drop")
    selected: list[int] = []
    bins = np.unique(quantiles)
    per_bin = max(1, max_targets // max(len(bins), 1))
    for value in bins:
        nodes = candidates[np.asarray(quantiles) == value]
        take = min(per_bin, nodes.size)
        selected.extend(rng.choice(nodes, size=take, replace=False).tolist())
    if len(selected) < max_targets:
        remaining = np.setdiff1d(candidates, np.asarray(selected, dtype=np.int64))
        take = min(max_targets - len(selected), remaining.size)
        selected.extend(rng.choice(remaining, size=take, replace=False).tolist())
    return np.asarray(sorted(selected[:max_targets]), dtype=np.int64)
