from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .graph_ops import build_operator, graph_diagnostics, operator_for_protocol
from .membership import sample_membership
from .metrics import classifier_attack_metrics, distribution_diagnostics, scalar_attack_metrics
from .models import classifier_alignment, fit_ridge, leverage, per_node_outputs
from .observations import neighbor_inference_effects
from .profiles import practical_proxy_profiles, structural_profiles
from .statistics import graph_blocks
from .types import GraphData, MembershipDesign, RidgeFit
from .utils import stable_seed


def _cross_fitted_predictions(graph: GraphData, design: np.ndarray, ridge: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.zeros(graph.num_nodes, dtype=np.int8)
    for label in np.unique(graph.y):
        nodes = np.flatnonzero(graph.y == label)
        rng.shuffle(nodes)
        folds[nodes[::2]] = 0
        folds[nodes[1::2]] = 1
    predictions = np.empty_like(graph.y)
    for fold in (0, 1):
        train = folds != fold
        fit = fit_ridge(design, graph.y, train, ridge)
        outputs = per_node_outputs(fit, design, graph.y)
        predictions[folds == fold] = outputs["prediction"][folds == fold]
    return predictions


def _query_design(
    graph: GraphData,
    membership: MembershipDesign,
    query_protocol: str,
    aggregation: str,
    include_self: bool,
) -> np.ndarray:
    member_op = operator_for_protocol(
        graph.adjacency,
        membership.member_mask,
        query_protocol,
        "member",
        aggregation=aggregation,
        include_self=include_self,
    )
    nonmember_op = operator_for_protocol(
        graph.adjacency,
        membership.member_mask,
        query_protocol,
        "nonmember",
        aggregation=aggregation,
        include_self=include_self,
    )
    member_design = member_op.aggregate(graph.x)
    nonmember_design = nonmember_op.aggregate(graph.x)
    result = nonmember_design.copy()
    result[membership.member_mask] = member_design[membership.member_mask]
    return result


def _flatten(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _safe_classifier_metrics(
    features: np.ndarray,
    membership: np.ndarray,
    blocks: np.ndarray,
    seed: int,
    repeats: int,
) -> dict[str, Any]:
    try:
        return classifier_attack_metrics(features, membership, blocks, seed=seed, repeats=repeats)
    except ValueError as exc:
        return {"error": str(exc), "auc": float("nan"), "ks_advantage": float("nan")}


def _variant_fit(base_fit: RidgeFit, graph: GraphData, variant: str) -> RidgeFit:
    if variant == "learned":
        return base_fit
    if base_fit.coef.ndim != 1 or graph.mu is None:
        raise ValueError(f"Classifier variant {variant} is binary-CSBM only")
    if variant == "fixed_mu":
        coefficient = graph.mu.copy()
    elif variant == "positive_alignment_control":
        coefficient = base_fit.coef.copy()
        if float(np.dot(coefficient, graph.mu)) < 0.0:
            coefficient *= -1.0
    else:
        raise ValueError(f"Unknown classifier variant: {variant}")
    return replace(base_fit, coef=coefficient)


def evaluate_graph_condition(
    graph: GraphData,
    membership: MembershipDesign,
    *,
    ridge: float,
    query_protocol: str,
    aggregation: str,
    include_self: bool,
    condition_metadata: dict[str, Any],
    attack_seed: int,
    attack_repeats: int = 3,
    bootstrap_blocks: int = 20,
    classifier_variant: str = "learned",
) -> dict[str, pd.DataFrame]:
    """Fit one target model and emit node, trial, diagnostic and check tables."""

    full_operator = build_operator(
        graph.adjacency, active_mask=None, aggregation=aggregation, include_self=include_self
    )
    train_operator = build_operator(
        graph.adjacency,
        active_mask=None if membership.unit == "label" else membership.member_mask,
        aggregation=aggregation,
        include_self=include_self,
    )
    train_design = train_operator.aggregate(graph.x)
    base_fit = fit_ridge(train_design, graph.y, membership.member_mask, ridge)
    fit = _variant_fit(base_fit, graph, classifier_variant)
    query_design = _query_design(
        graph, membership, query_protocol, aggregation=aggregation, include_self=include_self
    )
    outputs = per_node_outputs(fit, query_design, graph.y)
    full_profiles = structural_profiles(graph, full_operator)
    predictions_crossfit = _cross_fitted_predictions(
        graph,
        full_operator.aggregate(graph.x),
        ridge,
        stable_seed(attack_seed, "crossfit"),
    )
    practical = practical_proxy_profiles(graph, full_operator, predictions_crossfit)
    practical = practical.rename(
        columns={"proxy_prediction_agreement": "proxy_crossfit_prediction_agreement"}
    )
    target_proxy = practical_proxy_profiles(graph, full_operator, outputs["prediction"])[
        ["node_id", "proxy_prediction_agreement"]
    ].rename(columns={"proxy_prediction_agreement": "proxy_target_prediction_agreement"})
    neighbor = neighbor_inference_effects(graph, fit, full_operator)
    blocks = graph_blocks(graph.adjacency, min(bootstrap_blocks, graph.num_nodes), seed=attack_seed)

    node = full_profiles.merge(practical, on="node_id").merge(target_proxy, on="node_id").merge(neighbor, on="node_id")
    node["membership"] = membership.member_mask.astype(np.int8)
    node["class_label"] = graph.y
    node["propensity"] = membership.propensity
    node["block_id"] = blocks
    for name in ("margin", "logistic_loss", "squared_loss", "confidence", "correct"):
        node[name] = outputs[name]
    node["neighbor_composite_sum"] = -node["logistic_loss"] - node["neighbor_inference_mean"]
    node["leverage"] = leverage(fit, query_design)
    alignment = classifier_alignment(fit, graph.mu)
    node["classifier_alignment"] = alignment
    node["classifier_variant"] = classifier_variant
    for key, value in condition_metadata.items():
        node[key] = value
    node["graph_id"] = graph.graph_id
    node["split_id"] = membership.split_id
    node["membership_unit"] = membership.unit
    node["sampler"] = membership.sampler
    node["query_protocol"] = query_protocol
    node["aggregation"] = aggregation
    node["graph_seed"] = graph.metadata.get("seed", np.nan)
    node["membership_seed"] = membership.seed
    node["attack_seed"] = int(attack_seed)
    node["propensity_method"] = membership.propensity_method
    node["propensity_mc_draws"] = membership.propensity_mc_draws

    labels = node["membership"].to_numpy(np.int8)
    trial: dict[str, Any] = {
        **condition_metadata,
        "graph_id": graph.graph_id,
        "split_id": membership.split_id,
        "membership_unit": membership.unit,
        "sampler": membership.sampler,
        "query_protocol": query_protocol,
        "aggregation": aggregation,
        "classifier_variant": classifier_variant,
        "learned_attack_evaluation_unit": "reported_per_attack_in_split_strategy",
        "ridge_objective": "mean_squared_error_plus_eta_l2",
        "graph_seed": graph.metadata.get("seed", np.nan),
        "membership_seed": membership.seed,
        "attack_seed": int(attack_seed),
        "propensity_method": membership.propensity_method,
        "propensity_mc_draws": membership.propensity_mc_draws,
        "classifier_alignment": alignment,
        "lambda_times_alignment": float(graph.metadata.get("lambda", np.nan)) * alignment,
        "member_accuracy": float(node.loc[node.membership == 1, "correct"].mean()),
        "nonmember_accuracy": float(node.loc[node.membership == 0, "correct"].mean()),
        "member_logistic_risk": float(node.loc[node.membership == 1, "logistic_loss"].mean()),
        "nonmember_logistic_risk": float(node.loc[node.membership == 0, "logistic_loss"].mean()),
        "member_squared_risk": float(node.loc[node.membership == 1, "squared_loss"].mean()),
        "nonmember_squared_risk": float(node.loc[node.membership == 0, "squared_loss"].mean()),
        "member_neighbor_inference_mean": float(node.loc[node.membership == 1, "neighbor_inference_mean"].mean()),
        "nonmember_neighbor_inference_mean": float(node.loc[node.membership == 0, "neighbor_inference_mean"].mean()),
        "neighbor_inference_membership_gap": float(
            node.loc[node.membership == 1, "neighbor_inference_mean"].mean()
            - node.loc[node.membership == 0, "neighbor_inference_mean"].mean()
        ),
        "composite_membership_mean_gap": float(
            node.loc[node.membership == 1, "neighbor_composite_sum"].mean()
            - node.loc[node.membership == 0, "neighbor_composite_sum"].mean()
        ),
        "mean_Psi": float(np.nanmean(node["Psi"])),
        "var_Psi": float(np.nanvar(node["Psi"])),
        "member_mean_Psi": float(np.nanmean(node.loc[node.membership == 1, "Psi"])),
        "nonmember_mean_Psi": float(np.nanmean(node.loc[node.membership == 0, "Psi"])),
        **graph_diagnostics(graph.adjacency),
    }
    scalar_specs = {
        "margin": (node["margin"].to_numpy(), False),
        "logistic_loss": (node["logistic_loss"].to_numpy(), True),
        "squared_loss": (node["squared_loss"].to_numpy(), True),
        "neighbor_inference": (node["neighbor_inference_mean"].to_numpy(), False),
        "neighbor_composite": (node["neighbor_composite_sum"].to_numpy(), False),
    }
    if np.all(np.isfinite(node["propensity"])):
        scalar_specs["propensity"] = (node["propensity"].to_numpy(), False)
        clipped_propensity = np.clip(node["propensity"].to_numpy(float), 1e-9, 1.0 - 1e-9)
        trial["propensity_brier"] = float(np.mean(np.square(labels - clipped_propensity)))
        trial["propensity_log_loss"] = float(
            -np.mean(labels * np.log(clipped_propensity) + (1 - labels) * np.log(1 - clipped_propensity))
        )
    for name, (values, lower) in scalar_specs.items():
        trial.update(_flatten(f"attack_{name}", scalar_attack_metrics(labels, values, lower_is_member=lower)))
    null_labels = labels.copy()
    np.random.default_rng(stable_seed(attack_seed, "membership-null")).shuffle(null_labels)
    trial.update(
        _flatten(
            "attack_permuted_membership_null_logistic_loss",
            scalar_attack_metrics(
                null_labels,
                node["logistic_loss"].to_numpy(),
                lower_is_member=True,
            ),
        )
    )

    oracle_columns = ["H", "V", "Psi", "degree"]
    practical_columns = ["proxy_degree", "proxy_V", "proxy_feature_cosine", "proxy_neighbor_feature_dispersion"]
    crossfit_columns = practical_columns + ["proxy_crossfit_prediction_agreement"]
    attack_sets = {
        "loss_only": ["logistic_loss"],
        "struct_oracle": oracle_columns,
        "struct_practical": practical_columns,
        "proxy_crossfit": crossfit_columns,
        "joint_oracle_loss": oracle_columns + ["logistic_loss"],
        "joint_practical_loss": crossfit_columns + ["logistic_loss"],
        "composite_vector": ["logistic_loss", "neighbor_inference_mean"],
    }
    for name, columns in attack_sets.items():
        values = node[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        result = _safe_classifier_metrics(values, labels, blocks, stable_seed(attack_seed, name), attack_repeats)
        trial.update(_flatten(f"classifier_{name}", result))

    diagnostics: list[dict[str, Any]] = []
    for observation in ("margin", "logistic_loss", "squared_loss", "neighbor_inference_mean", "neighbor_composite_sum"):
        for record in distribution_diagnostics(node[observation].to_numpy(), labels, node["Psi"].to_numpy()):
            diagnostics.append(
                {
                    **condition_metadata,
                    "graph_id": graph.graph_id,
                    "split_id": membership.split_id,
                    "membership_unit": membership.unit,
                    "sampler": membership.sampler,
                    "query_protocol": query_protocol,
                    "aggregation": aggregation,
                    "classifier_variant": classifier_variant,
                    "observation": observation,
                    **record,
                }
            )

    # A common-variance Gaussian prediction is an audited approximation, never
    # substituted for the empirical attack metric.
    member_loss = node.loc[node.membership == 1, "logistic_loss"].to_numpy(float)
    nonmember_loss = node.loc[node.membership == 0, "logistic_loss"].to_numpy(float)
    pooled_variance = (
        (member_loss.size - 1) * np.var(member_loss, ddof=1)
        + (nonmember_loss.size - 1) * np.var(nonmember_loss, ddof=1)
    ) / max(member_loss.size + nonmember_loss.size - 2, 1)
    pooled_std = float(np.sqrt(max(pooled_variance, 0.0)))
    mean_gap = float(nonmember_loss.mean() - member_loss.mean())
    gaussian_adv = 0.0 if pooled_std == 0 else float(2 * stats.norm.cdf(abs(mean_gap) / (2 * pooled_std)) - 1)
    gaussian_auc = 0.5 if pooled_std == 0 else float(stats.norm.cdf(mean_gap / (np.sqrt(2.0) * pooled_std)))
    gaussian_tpr_1 = 0.01 if pooled_std == 0 else float(stats.norm.cdf(stats.norm.ppf(0.01) + mean_gap / pooled_std))
    gaussian_tpr_5 = 0.05 if pooled_std == 0 else float(stats.norm.cdf(stats.norm.ppf(0.05) + mean_gap / pooled_std))
    trial["gaussian_predicted_loss_advantage"] = gaussian_adv
    trial["gaussian_predicted_loss_auc"] = gaussian_auc
    trial["gaussian_predicted_tpr_at_1pct_fpr"] = gaussian_tpr_1
    trial["gaussian_predicted_tpr_at_5pct_fpr"] = gaussian_tpr_5
    trial["gaussian_empirical_advantage_error"] = gaussian_adv - float(trial["attack_logistic_loss_ks_advantage"])
    trial["gaussian_empirical_auc_error"] = gaussian_auc - float(trial["attack_logistic_loss_auc"])
    trial["gaussian_empirical_tpr_1pct_error"] = gaussian_tpr_1 - float(trial["attack_logistic_loss_tpr_at_1pct_fpr"])
    trial["gaussian_empirical_tpr_5pct_error"] = gaussian_tpr_5 - float(trial["attack_logistic_loss_tpr_at_5pct_fpr"])
    is_binary = np.unique(graph.y).size == 2
    margin_definition = "binary_signed_logit" if is_binary else "multiclass_log_odds"
    node["margin_definition"] = margin_definition
    trial["margin_definition"] = margin_definition
    trial["margin_logistic_ks_invariance_error"] = abs(
        float(trial["attack_margin_ks_advantage"])
        - float(trial["attack_logistic_loss_ks_advantage"])
    )
    trial["margin_logistic_ks_applicability"] = "applicable_exact_bijection"
    trial["margin_squared_ks_difference"] = abs(
        float(trial["attack_margin_ks_advantage"]) - float(trial["attack_squared_loss_ks_advantage"])
    )

    margin_check = {
        **condition_metadata,
        "graph_id": graph.graph_id,
        "split_id": membership.split_id,
        "check_id": "logistic_margin_monotone_ks",
        "estimate": trial["margin_logistic_ks_invariance_error"],
        "criterion": "absolute error <= 1e-12 for binary signed or multiclass log-odds margin",
        "decision": (
            "SUPPORTED"
            if trial["margin_logistic_ks_invariance_error"] <= 1e-12
            else "FALSIFIED"
        ),
    }

    checks = [
        margin_check,
        {
            **condition_metadata,
            "graph_id": graph.graph_id,
            "split_id": membership.split_id,
            "check_id": "equal_variance_band_loss",
            "estimate": next(
                record["variance_ratio_member_to_nonmember"]
                for record in diagnostics
                if record["observation"] == "logistic_loss" and record["scope"] == "overall"
            ),
            "criterion": "variance ratio in [0.8, 1.25]",
            "decision": "INCONCLUSIVE",
        },
    ]
    ratio = float(checks[-1]["estimate"])
    checks[-1]["decision"] = "SUPPORTED" if 0.8 <= ratio <= 1.25 else "FALSIFIED"
    return {
        "node_records": node,
        "trial_metrics": pd.DataFrame([trial]),
        "diagnostics": pd.DataFrame(diagnostics),
        "scientific_checks": pd.DataFrame(checks),
    }


def make_membership(
    graph: GraphData,
    *,
    sampler: str,
    unit: str,
    train_ratio: float,
    split_seed: int,
    bias_strength: float,
    propensity_mc_draws: int = 256,
) -> MembershipDesign:
    return sample_membership(
        graph,
        sampler=sampler,
        unit=unit,
        train_ratio=train_ratio,
        seed=split_seed,
        bias_strength=bias_strength,
        propensity_mc_draws=propensity_mc_draws,
    )
