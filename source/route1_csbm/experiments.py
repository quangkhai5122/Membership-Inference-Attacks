from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from math import ceil, log, sqrt
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.random_projection import GaussianRandomProjection

from .artifacts import RunArtifacts
from .counterfactuals import OBSERVATIONS, choose_audit_targets, decompose_target
from .csbm import (
    CSBMConfig,
    degree_preserving_homophily_rewire,
    degree_preserving_homophily_rewire_path,
    generate_csbm,
)
from .engine import evaluate_graph_condition, make_membership
from .graph_ops import (
    build_operator,
    graph_diagnostics,
    propagation_spectral_moments,
    propagation_spectrum,
)
from .neural_models import (
    NEURAL_REPRODUCIBILITY_VERSION,
    NeuralModelSpec,
    evaluate_architecture_condition,
)
from .profiles import profile_concentration_metrics, structural_profiles
from .profile_adjustment import AdjustmentThresholds, adjust_profile_panel
from .real_data import load_real_graph
from .statistics import cluster_bootstrap_metric, graph_blocks, paired_replicate_bootstrap
from .utils import condition_id, stable_seed


EXPERIMENTS = {
    "E1": "signed_lambda",
    "E2": "membership_semantics",
    "E3": "score_distribution",
    "E4": "counterfactual_decomposition",
    "E5": "degree_regimes",
    "E6": "controlled_heterogeneity",
    "E7": "profile_observability",
    "E8": "dependence_aware_uncertainty",
    "E9": "real_graphs",
    "E10": "profile_adjustment",
    "E11": "architecture_transfer",
}


def _replicas(section: dict[str, Any], key: str = "graph_replicas") -> Iterable[int]:
    index_key = key.removesuffix("replicas") + "replica_indices"
    if index_key in section:
        return [int(value) for value in section[index_key]]
    if key == "graph_replicas" and "replica_indices" in section:
        return [int(value) for value in section["replica_indices"]]
    return range(int(section.get(key, 1)))


def _base_graph_config(config: dict[str, Any], *, seed: int, **overrides: Any) -> CSBMConfig:
    base = config["synthetic"]
    values = {
        "num_nodes": int(base["num_nodes"]),
        "feature_dim": int(base["feature_dim"]),
        "avg_degree": float(base["avg_degree"]),
        "lambda_value": float(base["lambda"]),
        "snr": float(base["snr"]),
        "sigma": float(base.get("sigma", 1.0)),
        "latent_heterogeneity": float(base.get("latent_heterogeneity", 0.0)),
        "seed": int(seed),
    }
    values.update(overrides)
    return CSBMConfig(**values)


def _evaluation_kwargs(config: dict[str, Any], section: dict[str, Any]) -> dict[str, Any]:
    return {
        "ridge": float(section.get("ridge", config["model"]["ridge"])),
        "aggregation": str(section.get("aggregation", config["model"].get("aggregation", "mean"))),
        "include_self": bool(section.get("include_self", config["model"].get("include_self", False))),
        "attack_repeats": int(section.get("attack_repeats", config["statistics"].get("attack_repeats", 3))),
        "bootstrap_blocks": int(section.get("bootstrap_blocks", config["statistics"].get("blocks", 20))),
    }


def _write_or_skip(
    artifacts: RunArtifacts,
    experiment: str,
    condition: str,
    metadata: dict[str, Any],
    tables_factory,
    *,
    resume: bool,
    dry_run: bool,
) -> None:
    required_versions = {
        key: value for key, value in metadata.items() if key.endswith("_version")
    }
    if resume and artifacts.is_complete(experiment, condition, required_versions):
        return
    if dry_run:
        print(f"[dry-run] {experiment}/{condition} {metadata}")
        return
    tables = tables_factory()
    artifacts.write_condition(experiment, condition, tables, metadata)


def run_e1(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E1"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    lambda_values = section.get("lambdas")
    if lambda_values is None:
        lambda_values = [
            float(sign) * float(magnitude)
            for magnitude, sign in product(section["abs_lambdas"], (-1, 1))
        ]
    node_counts = section.get("num_nodes", [config["synthetic"]["num_nodes"]])
    for replica, split_replica, value, degree, num_nodes, unit, variant in product(
        _replicas(section),
        _replicas(section, "split_replicas"),
        lambda_values,
        section["degrees"],
        node_counts,
        section.get("membership_units", ["node"]),
        section.get("classifier_variants", ["learned", "fixed_mu", "positive_alignment_control"]),
    ):
        value = float(value)
        abs_lambda = abs(value)
        pair_seed = stable_seed(base_seed, "E1", replica, split_replica, abs_lambda, degree, num_nodes)
        graph_seed = stable_seed(base_seed, "E1-graph", replica, abs_lambda, degree, num_nodes)
        graph = generate_csbm(
            _base_graph_config(
                config,
                seed=graph_seed,
                lambda_value=value,
                avg_degree=float(degree),
                num_nodes=int(num_nodes),
            )
        )
        membership = make_membership(
            graph,
            sampler="uniform",
            unit=str(unit),
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=pair_seed,
            bias_strength=float(config["membership"].get("bias_strength", 2.0)),
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        metadata = {
            "experiment": "E1",
            "condition_family": "signed_lambda",
            "graph_replica": replica,
            "split_replica": split_replica,
            "pair_id": f"E1-{replica}-{split_replica}-{abs_lambda}-{degree}-{num_nodes}-{unit}-{variant}",
            "lambda": value,
            "abs_lambda": float(abs_lambda),
            "avg_degree_target": float(degree),
            "num_nodes": graph.num_nodes,
            "snr": float(config["synthetic"]["snr"]),
        }
        condition = condition_id(**metadata, classifier_variant=variant)

        def factory(graph=graph, membership=membership, metadata=metadata, variant=variant, pair_seed=pair_seed):
            tables = evaluate_graph_condition(
                graph,
                membership,
                query_protocol=str(section.get("query_protocol", "full_symmetric")),
                condition_metadata=metadata,
                attack_seed=stable_seed(pair_seed, "attack", variant),
                classifier_variant=str(variant),
                **eval_kwargs,
            )
            if variant == "learned" and unit == "node" and int(section.get("decomposition_targets", 0)) > 0:
                targets = choose_audit_targets(
                    membership.member_mask,
                    # Pair the exact same targets for +|lambda| and -|lambda|.
                    # Node ids, labels, features, mask and this seed are shared
                    # across the signed pair; graph-dependent Psi is not.
                    np.arange(graph.num_nodes, dtype=np.float64),
                    int(section["decomposition_targets"]),
                    stable_seed(pair_seed, "signed-decomposition-targets"),
                )
                decomposition = pd.DataFrame(
                    [
                        {
                            **metadata,
                            **decompose_target(
                                graph,
                                membership,
                                int(target),
                                ridge=float(eval_kwargs["ridge"]),
                                query_protocol=str(section.get("query_protocol", "full_symmetric")),
                                aggregation=str(eval_kwargs["aggregation"]),
                                include_self=bool(eval_kwargs["include_self"]),
                            ),
                        }
                        for target in targets
                    ]
                )
                tables["decomposition"] = decomposition
                for column in (
                    "direct_exact_logistic_loss",
                    "graph_exact_neighbor_logistic_loss_mean",
                    "total_exact_composite_sum",
                    "influence_remainder_composite_sum",
                ):
                    tables["trial_metrics"][f"decomposition_mean_{column}"] = float(decomposition[column].mean())
            return tables

        _write_or_skip(artifacts, "E1", condition, metadata, factory, resume=resume, dry_run=dry_run)


def run_e2(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E2"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    for replica, split_replica, unit, sampler, protocol in product(
        _replicas(section),
        _replicas(section, "split_replicas"),
        section["membership_units"],
        section["samplers"],
        section["query_protocols"],
    ):
        graph_seed = stable_seed(base_seed, "E2-graph", replica)
        split_seed = stable_seed(base_seed, "E2-split", replica, split_replica, sampler)
        graph = generate_csbm(_base_graph_config(config, seed=graph_seed))
        membership = make_membership(
            graph,
            sampler=str(sampler),
            unit=str(unit),
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=split_seed,
            bias_strength=float(config["membership"].get("bias_strength", 2.0)),
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        metadata = {
            "experiment": "E2",
            "condition_family": "membership_semantics",
            "graph_replica": replica,
            "split_replica": split_replica,
            "sampler": sampler,
            "membership_unit": unit,
            "query_protocol": protocol,
            "lambda": float(config["synthetic"]["lambda"]),
            "avg_degree_target": float(config["synthetic"]["avg_degree"]),
            "num_nodes": graph.num_nodes,
        }
        condition = condition_id(**metadata)
        # Kept out of condition_id so an interrupted pre-fix E2 run is
        # overwritten in place rather than duplicated during aggregation.
        metadata["propensity_semantics_version"] = 2

        def factory(graph=graph, membership=membership, metadata=metadata, protocol=protocol, split_seed=split_seed):
            return evaluate_graph_condition(
                graph,
                membership,
                query_protocol=str(protocol),
                condition_metadata=metadata,
                attack_seed=stable_seed(split_seed, "attack"),
                **eval_kwargs,
            )

        _write_or_skip(artifacts, "E2", condition, metadata, factory, resume=resume, dry_run=dry_run)


def run_e3(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    """Repeated graph/mask kernels used to audit Gaussian and equal-variance claims."""

    section = config["experiments"]["E3"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    for replica, mask_replica, unit in product(
        _replicas(section), _replicas(section, "mask_replicas"), section.get("membership_units", ["label", "node"])
    ):
        graph_seed = stable_seed(base_seed, "E3-graph", replica)
        split_seed = stable_seed(base_seed, "E3-mask", replica, mask_replica)
        graph = generate_csbm(_base_graph_config(config, seed=graph_seed))
        membership = make_membership(
            graph,
            sampler="uniform",
            unit=str(unit),
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=split_seed,
            bias_strength=1.0,
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        metadata = {
            "experiment": "E3",
            "condition_family": "score_distribution",
            "graph_replica": replica,
            "mask_replica": mask_replica,
            "membership_unit": unit,
            "lambda": float(config["synthetic"]["lambda"]),
            "avg_degree_target": float(config["synthetic"]["avg_degree"]),
            "num_nodes": graph.num_nodes,
        }
        condition = condition_id(**metadata)

        def factory(graph=graph, membership=membership, metadata=metadata, split_seed=split_seed):
            return evaluate_graph_condition(
                graph,
                membership,
                query_protocol=str(section.get("query_protocol", "full_symmetric")),
                condition_metadata=metadata,
                attack_seed=stable_seed(split_seed, "attack"),
                **eval_kwargs,
            )

        _write_or_skip(artifacts, "E3", condition, metadata, factory, resume=resume, dry_run=dry_run)


def run_e4(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E4"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    design_version = int(section.get("design_version", 1))
    node_counts = section.get("num_nodes", [config["synthetic"]["num_nodes"]])
    degrees = section.get("degrees", [config["synthetic"]["avg_degree"]])
    ridge_etas = section.get(
        "ridge_etas", [section.get("ridge", config["model"]["ridge"])]
    )
    for replica, num_nodes, degree, unit, protocol, aggregation, ridge_eta in product(
        _replicas(section),
        node_counts,
        degrees,
        section.get("membership_units", ["label", "node"]),
        section.get("query_protocols", ["full_symmetric"]),
        section.get("aggregations", ["mean", "sum"]),
        ridge_etas,
    ):
        graph_seed = stable_seed(base_seed, f"E4-v{design_version}-graph", replica, num_nodes, degree)
        split_seed = stable_seed(base_seed, f"E4-v{design_version}-split", replica, num_nodes, degree)
        graph = generate_csbm(
            _base_graph_config(
                config,
                seed=graph_seed,
                num_nodes=int(num_nodes),
                avg_degree=float(degree),
            )
        )
        membership = make_membership(
            graph,
            sampler="uniform",
            unit=str(unit),
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=split_seed,
            bias_strength=1.0,
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        full_profiles = structural_profiles(graph, build_operator(graph.adjacency, aggregation=str(aggregation)))
        targets = choose_audit_targets(
            membership.member_mask,
            full_profiles["Psi"].to_numpy(float),
            int(section.get("max_targets", 20)),
            stable_seed(split_seed, "targets"),
        )
        metadata = {
            "experiment": "E4",
            "condition_family": "counterfactual_decomposition",
            "e4_design_version": design_version,
            "graph_replica": replica,
            "membership_unit": unit,
            "query_protocol": protocol,
            "aggregation": aggregation,
            "ridge_eta": float(ridge_eta),
            "lambda": float(config["synthetic"]["lambda"]),
            "avg_degree_target": float(degree),
            "num_nodes": graph.num_nodes,
        }
        condition = condition_id(**metadata)

        def factory(graph=graph, membership=membership, targets=targets, metadata=metadata, protocol=protocol, aggregation=aggregation, ridge_eta=ridge_eta):
            rows = [
                {
                    **metadata,
                    **decompose_target(
                        graph,
                        membership,
                        int(target),
                        ridge=float(ridge_eta),
                        query_protocol=str(protocol),
                        aggregation=str(aggregation),
                        include_self=bool(eval_kwargs["include_self"]),
                    ),
                }
                for target in targets
            ]
            decomposition = pd.DataFrame(rows)
            max_telescoping = max(
                float(decomposition[f"telescoping_error_{name}"].abs().max()) for name in OBSERVATIONS
            )
            max_loo = float(decomposition["loo_identity_error"].max())
            max_sherman = float(decomposition["sherman_coef_error"].max())
            if max_telescoping > 1e-10 or max_loo > 1e-7 or max_sherman > 1e-7:
                raise AssertionError(
                    f"Counterfactual invariant failed: telescoping={max_telescoping:g}, "
                    f"LOO={max_loo:g}, Sherman={max_sherman:g}"
                )
            if unit == "label":
                graph_component = max(
                    float(decomposition[f"graph_exact_{name}"].abs().max()) for name in OBSERVATIONS
                )
                if graph_component > 1e-10:
                    raise AssertionError(f"Label membership changed graph training component: {graph_component:g}")
            checks = pd.DataFrame(
                [
                    {**metadata, "check_id": "exact_telescoping", "estimate": max_telescoping, "criterion": "<=1e-10", "decision": "SUPPORTED"},
                    {**metadata, "check_id": "ridge_loo_identity", "estimate": max_loo, "criterion": "<=1e-7", "decision": "SUPPORTED"},
                    {**metadata, "check_id": "sherman_row_deletion", "estimate": max_sherman, "criterion": "<=1e-7", "decision": "SUPPORTED"},
                ]
            )
            return {"decomposition": decomposition, "scientific_checks": checks}

        _write_or_skip(artifacts, "E4", condition, metadata, factory, resume=resume, dry_run=dry_run)


def _resolve_degree(mode: Any, n: int) -> tuple[float, str]:
    if isinstance(mode, (int, float)):
        return float(mode), "fixed_sparse" if float(mode) <= 8 else "fixed"
    text = str(mode).lower()
    if text in {"logn", "log_n"}:
        return float(ceil(log(n))), "growing_logn"
    if text in {"3logn", "3log_n"}:
        return float(ceil(3 * log(n))), "growing_3logn"
    if text in {"sqrtn", "sqrt_n"}:
        return float(ceil(sqrt(n))), "growing_sqrtn"
    return float(text), "fixed"


def run_e5(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E5"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    for replica, n, mode in product(_replicas(section), section["num_nodes"], section["degree_modes"]):
        degree, regime = _resolve_degree(mode, int(n))
        if degree >= int(n) - 1:
            continue
        graph_seed = stable_seed(base_seed, "E5-graph", replica, n, mode)
        split_seed = stable_seed(base_seed, "E5-split", replica, n, mode)
        graph = generate_csbm(
            _base_graph_config(config, seed=graph_seed, num_nodes=int(n), avg_degree=degree)
        )
        membership = make_membership(
            graph,
            sampler="uniform",
            unit="label",
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=split_seed,
            bias_strength=1.0,
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        metadata = {
            "experiment": "E5",
            "condition_family": "degree_regimes",
            "graph_replica": replica,
            "num_nodes": int(n),
            "degree_mode": str(mode),
            "degree_regime": regime,
            "degree_over_log_n": degree / max(log(int(n)), 1e-12),
            "avg_degree_target": degree,
            "lambda": float(config["synthetic"]["lambda"]),
        }
        condition = condition_id(**metadata)

        def factory(graph=graph, membership=membership, metadata=metadata, split_seed=split_seed, degree=degree):
            tables = evaluate_graph_condition(
                graph,
                membership,
                query_protocol="full_symmetric",
                condition_metadata=metadata,
                attack_seed=stable_seed(split_seed, "attack"),
                **eval_kwargs,
            )
            concentration = profile_concentration_metrics(
                tables["node_records"],
                lambda_value=float(config["synthetic"]["lambda"]),
                avg_degree=degree,
                snr=float(config["synthetic"]["snr"]),
            )
            for key, value in concentration.items():
                tables["trial_metrics"][key] = value
            return tables

        _write_or_skip(artifacts, "E5", condition, metadata, factory, resume=resume, dry_run=dry_run)


def _homophilous_edge_count(graph) -> int:
    u, v = sparse.triu(graph.adjacency, k=1).nonzero()
    return int(np.sum(graph.y[u] == graph.y[v]))


def _run_e6_legacy(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E6"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    lambdas = section.get("lambdas", [config["synthetic"]["lambda"]])
    for replica, lambda_value, strength in product(_replicas(section), lambdas, section["rewire_strengths"]):
        graph_seed = stable_seed(base_seed, "E6-graph", replica, lambda_value)
        split_seed = stable_seed(base_seed, "E6-split", replica)
        base_graph = generate_csbm(_base_graph_config(config, seed=graph_seed, lambda_value=float(lambda_value)))
        graph = degree_preserving_homophily_rewire(
            base_graph,
            float(strength),
            stable_seed(base_seed, "E6-rewire", replica, strength),
            mean_tolerance=float(section.get("mean_tolerance", 0.01)),
            proposals_per_edge=int(section.get("proposals_per_edge", 20)),
        )
        membership = make_membership(
            graph,
            sampler="uniform",
            unit=str(section.get("membership_unit", "label")),
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=split_seed,
            bias_strength=1.0,
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        degree_difference = float(
            np.max(
                np.abs(
                    np.asarray(graph.adjacency.sum(axis=1)).ravel()
                    - np.asarray(base_graph.adjacency.sum(axis=1)).ravel()
                )
            )
        )
        hom_edge_difference = _homophilous_edge_count(graph) - _homophilous_edge_count(base_graph)
        base_profile = structural_profiles(base_graph, build_operator(base_graph.adjacency, aggregation="mean"))
        changed_profile = structural_profiles(graph, build_operator(graph.adjacency, aggregation="mean"))
        mean_psi_difference = float(np.nanmean(changed_profile["Psi"]) - np.nanmean(base_profile["Psi"]))
        accepted_swaps = int(graph.metadata.get("rewire_accepted", 0))
        target_swaps = int(graph.metadata.get("rewire_target_accepts", 0))
        local_var_before = float(graph.metadata.get("local_homophily_var_before", np.nanvar(base_profile["local_homophily"])))
        local_var_after = float(graph.metadata.get("local_homophily_var_after", np.nanvar(changed_profile["local_homophily"])))
        variance_direction_ok = (
            float(strength) == 0.0
            or np.sign(local_var_after - local_var_before) == np.sign(float(strength))
        )
        acceptance_fraction = 1.0 if float(strength) == 0.0 else accepted_swaps / max(target_swaps, 1)
        effect_achieved = bool(variance_direction_ok and acceptance_fraction >= float(section.get("min_acceptance_fraction", 0.2)))
        metadata = {
            "experiment": "E6",
            "condition_family": "controlled_heterogeneity",
            "graph_replica": replica,
            "pair_id": f"E6-{replica}-{lambda_value}",
            "rewire_strength": float(strength),
            "degree_sequence_max_diff": degree_difference,
            "homophilous_edge_count_diff": hom_edge_difference,
            "mean_Psi_diff_from_base": mean_psi_difference,
            "rewire_accepted": accepted_swaps,
            "rewire_target_accepts": target_swaps,
            "rewire_acceptance_fraction": acceptance_fraction,
            "local_homophily_var_before": local_var_before,
            "local_homophily_var_after": local_var_after,
            "lambda": float(lambda_value),
            "avg_degree_target": float(config["synthetic"]["avg_degree"]),
            "num_nodes": graph.num_nodes,
        }
        condition = condition_id(**metadata)

        def factory(graph=graph, membership=membership, metadata=metadata, split_seed=split_seed):
            tables = evaluate_graph_condition(
                graph,
                membership,
                query_protocol="full_symmetric",
                condition_metadata=metadata,
                attack_seed=stable_seed(split_seed, "attack"),
                **eval_kwargs,
            )
            before = graph_diagnostics(base_graph.adjacency)
            after = graph_diagnostics(graph.adjacency)
            audit = {f"nuisance_delta_{key}": after[key] - before[key] for key in before}
            for key, value in audit.items():
                tables["trial_metrics"][key] = value
            valid = (
                degree_difference == 0.0
                and hom_edge_difference == 0
                and abs(mean_psi_difference) <= float(section.get("mean_psi_tolerance", 0.05))
            )
            usable = bool(valid and effect_achieved)
            tables["trial_metrics"]["intervention_valid_for_causal_comparison"] = usable
            extra = pd.DataFrame(
                [
                    {
                        **metadata,
                        "check_id": "rewire_invariants",
                        "estimate": max(degree_difference, abs(hom_edge_difference), abs(mean_psi_difference)),
                        "criterion": "degree sequence and homophilous edge count exact; mean Psi within tolerance",
                        "decision": "SUPPORTED" if valid else "FALSIFIED",
                    },
                    {
                        **metadata,
                        "check_id": "rewire_effect_achieved",
                        "estimate": acceptance_fraction,
                        "criterion": "variance moves in requested direction and accepted/target swaps >= configured minimum",
                        "decision": "SUPPORTED" if effect_achieved else "INCONCLUSIVE",
                    },
                ]
            )
            tables["scientific_checks"] = pd.concat([tables["scientific_checks"], extra], ignore_index=True)
            return tables

        _write_or_skip(artifacts, "E6", condition, metadata, factory, resume=resume, dry_run=dry_run)


def _e6_candidate_audit(
    base_graph,
    candidate_graph,
    *,
    target_ratio: float,
    spectral_rank: int,
    base_profile: pd.DataFrame,
    base_diagnostics: dict[str, float],
    base_spectrum: np.ndarray,
    base_spectral_moments: dict[str, float],
) -> dict[str, Any]:
    candidate_profile = structural_profiles(
        candidate_graph, build_operator(candidate_graph.adjacency, aggregation="mean")
    )
    candidate_diagnostics = graph_diagnostics(candidate_graph.adjacency)
    candidate_spectrum = propagation_spectrum(
        candidate_graph.adjacency, rank=spectral_rank, aggregation="mean"
    )
    candidate_spectral_moments = propagation_spectral_moments(
        candidate_graph.adjacency, aggregation="mean"
    )
    base_var = float(np.nanvar(base_profile["Psi"]))
    candidate_var = float(np.nanvar(candidate_profile["Psi"]))
    actual_ratio = candidate_var / base_var if base_var > 1e-12 else np.nan
    mean_difference = float(np.nanmean(candidate_profile["Psi"]) - np.nanmean(base_profile["Psi"]))
    pooled_sd = float(np.sqrt(max(0.5 * (base_var + candidate_var), 1e-12)))
    finite_spectrum = np.isfinite(base_spectrum) & np.isfinite(candidate_spectrum)
    spectrum_rmse = (
        float(np.sqrt(np.mean(np.square(candidate_spectrum[finite_spectrum] - base_spectrum[finite_spectrum]))))
        if finite_spectrum.any()
        else np.nan
    )
    degree_difference = float(
        np.max(
            np.abs(
                np.asarray(candidate_graph.adjacency.sum(axis=1)).ravel()
                - np.asarray(base_graph.adjacency.sum(axis=1)).ravel()
            )
        )
    )
    hom_edge_difference = _homophilous_edge_count(candidate_graph) - _homophilous_edge_count(base_graph)
    triangle_delta = float(candidate_diagnostics["triangle_count"] - base_diagnostics["triangle_count"])
    triangle_relative = abs(triangle_delta) / max(abs(float(base_diagnostics["triangle_count"])), 1.0)
    clustering_delta = float(candidate_diagnostics["global_clustering"] - base_diagnostics["global_clustering"])
    record: dict[str, Any] = {
        "target_var_Psi_ratio": float(target_ratio),
        "actual_var_Psi_ratio": actual_ratio,
        "dose_relative_error": abs(actual_ratio - target_ratio) / max(abs(target_ratio), 1e-12),
        "mean_Psi_diff_from_base": mean_difference,
        "mean_Psi_standardized_diff": abs(mean_difference) / pooled_sd,
        "degree_sequence_max_diff": degree_difference,
        "homophilous_edge_count_diff": hom_edge_difference,
        "triangle_count_diff": triangle_delta,
        "triangle_relative_diff": triangle_relative,
        "global_clustering_diff": clustering_delta,
        "propagation_spectrum_rmse": spectrum_rmse,
        "propagation_spectral_moment_2_relative_diff": abs(
            candidate_spectral_moments["propagation_spectral_moment_2"]
            - base_spectral_moments["propagation_spectral_moment_2"]
        )
        / max(abs(base_spectral_moments["propagation_spectral_moment_2"]), 1e-12),
        "propagation_spectral_moment_4_relative_diff": abs(
            candidate_spectral_moments["propagation_spectral_moment_4"]
            - base_spectral_moments["propagation_spectral_moment_4"]
        )
        / max(abs(base_spectral_moments["propagation_spectral_moment_4"]), 1e-12),
        "num_components_diff": float(candidate_diagnostics["num_components"] - base_diagnostics["num_components"]),
        "largest_component_fraction_diff": float(
            candidate_diagnostics["largest_component_fraction"]
            - base_diagnostics["largest_component_fraction"]
        ),
        "rewire_accepted": int(candidate_graph.metadata.get("rewire_accepted", 0)),
        "rewire_target_accepts": int(candidate_graph.metadata.get("rewire_target_accepts", 0)),
        "local_homophily_var_before": float(candidate_graph.metadata.get("local_homophily_var_before", np.nan)),
        "local_homophily_var_after": float(candidate_graph.metadata.get("local_homophily_var_after", np.nan)),
    }
    for index, value in enumerate(candidate_spectrum, start=1):
        record[f"propagation_sigma_{index}"] = float(value)
    return record


def _e6_candidate_bank(
    base_graph,
    *,
    section: dict[str, Any],
    seed: int,
) -> list[tuple[Any, dict[str, Any]]]:
    """Generate a pre-outcome, nested candidate bank once per base graph."""

    matching = section.get("matching", {})
    spectral_rank = int(matching.get("spectral_rank", 8))
    base_profile = structural_profiles(
        base_graph, build_operator(base_graph.adjacency, aggregation="mean")
    )
    base_diagnostics = graph_diagnostics(base_graph.adjacency)
    base_spectrum = propagation_spectrum(
        base_graph.adjacency, rank=spectral_rank, aggregation="mean"
    )
    base_spectral_moments = propagation_spectral_moments(
        base_graph.adjacency, aggregation="mean"
    )
    candidates: list[tuple[Any, dict[str, Any]]] = []

    def append_candidate(candidate, strength: float, restart: int, stream_seed: int) -> None:
        audit = _e6_candidate_audit(
            base_graph,
            candidate,
            target_ratio=1.0,
            spectral_rank=spectral_rank,
            base_profile=base_profile,
            base_diagnostics=base_diagnostics,
            base_spectrum=base_spectrum,
            base_spectral_moments=base_spectral_moments,
        )
        audit.update(
            {
                "candidate_strength": float(strength),
                "candidate_restart": int(restart),
                "candidate_seed": int(stream_seed),
                "candidate_id": f"{strength:+.8f}|{restart}|{int(stream_seed)}",
            }
        )
        candidates.append((candidate, audit))

    append_candidate(base_graph, 0.0, 0, stable_seed(seed, "base"))
    magnitudes = sorted(
        {
            abs(float(value))
            for value in section.get(
                "candidate_strength_magnitudes",
                [0.0025, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08],
            )
            if float(value) != 0.0
        }
    )
    for direction in (-1.0, 1.0):
        strengths = [direction * magnitude for magnitude in magnitudes]
        for restart in range(int(section.get("candidate_restarts", 3))):
            stream_seed = stable_seed(seed, "candidate-stream", direction, restart)
            path = degree_preserving_homophily_rewire_path(
                base_graph,
                strengths,
                stream_seed,
                mean_tolerance=float(section.get("mean_tolerance", 0.005)),
                proposals_per_edge=int(section.get("proposals_per_edge", 40)),
            )
            for strength in strengths:
                append_candidate(path[strength], strength, restart, stream_seed)
    return candidates


def _e6_select_candidate(
    candidate_bank: list[tuple[Any, dict[str, Any]]],
    *,
    target_ratio: float,
    section: dict[str, Any],
) -> tuple[Any, pd.DataFrame, dict[str, Any]]:
    """Select by preregistered structural constraints, never by outcomes."""

    matching = section.get("matching", {})
    direction = 0 if abs(float(target_ratio) - 1.0) <= 1e-12 else int(
        np.sign(float(target_ratio) - 1.0)
    )
    candidates: list[tuple[Any, dict[str, Any]]] = []
    for candidate, base_audit in candidate_bank:
        strength = float(base_audit["candidate_strength"])
        if direction == 0 and strength != 0.0:
            continue
        if direction != 0 and int(np.sign(strength)) not in (0, direction):
            continue
        audit = dict(base_audit)
        audit["target_var_Psi_ratio"] = float(target_ratio)
        audit["dose_relative_error"] = abs(
            audit["actual_var_Psi_ratio"] - float(target_ratio)
        ) / max(abs(float(target_ratio)), 1e-12)
        audit["hard_invariants_ok"] = bool(
            audit["degree_sequence_max_diff"] == 0.0
            and audit["homophilous_edge_count_diff"] == 0
        )
        audit["nuisance_constraints_ok"] = bool(
            audit["hard_invariants_ok"]
            and audit["mean_Psi_standardized_diff"]
            <= float(matching.get("mean_psi_standardized_tolerance", 0.05))
            and audit["triangle_relative_diff"]
            <= float(matching.get("triangle_relative_tolerance", 0.02))
            and abs(audit["global_clustering_diff"])
            <= float(matching.get("clustering_absolute_tolerance", 0.002))
            and audit["propagation_spectrum_rmse"]
            <= float(matching.get("propagation_spectrum_rmse_tolerance", 0.03))
            and audit["propagation_spectral_moment_2_relative_diff"]
            <= float(matching.get("spectral_moment_relative_tolerance", 0.03))
            and audit["propagation_spectral_moment_4_relative_diff"]
            <= float(matching.get("spectral_moment_relative_tolerance", 0.03))
        )
        audit["rewire_checkpoint_reached"] = bool(
            strength == 0.0
            or audit["rewire_accepted"] >= audit["rewire_target_accepts"]
        )
        audit["dose_constraint_ok"] = bool(
            audit["rewire_checkpoint_reached"]
            and audit["dose_relative_error"]
            <= float(matching.get("dose_relative_tolerance", 0.10))
        )
        audit["candidate_feasible"] = bool(
            audit["nuisance_constraints_ok"] and audit["dose_constraint_ok"]
        )
        nuisance_score = (
            audit["mean_Psi_standardized_diff"]
            + audit["triangle_relative_diff"]
            + abs(audit["global_clustering_diff"])
            + audit["propagation_spectrum_rmse"]
            + audit["propagation_spectral_moment_2_relative_diff"]
            + audit["propagation_spectral_moment_4_relative_diff"]
        )
        audit["candidate_selection_score"] = float(
            audit["dose_relative_error"] + nuisance_score
        )
        candidates.append((candidate, audit))

    feasible = [item for item in candidates if item[1]["candidate_feasible"]]
    pool = feasible if feasible else candidates
    selected_graph, selected_audit = min(
        pool,
        key=lambda item: (
            item[1]["dose_relative_error"],
            item[1]["candidate_selection_score"],
            item[1]["candidate_seed"],
        ),
    )
    records = []
    for _, audit in candidates:
        record = dict(audit)
        record["selected_candidate"] = bool(
            audit["candidate_id"] == selected_audit["candidate_id"]
        )
        records.append(record)
    return selected_graph, pd.DataFrame(records), selected_audit


def _e6_matched_candidate(
    base_graph,
    *,
    target_ratio: float,
    section: dict[str, Any],
    seed: int,
) -> tuple[Any, pd.DataFrame, dict[str, Any]]:
    """Compatibility wrapper used by focused tests and one-off pilots."""

    bank = _e6_candidate_bank(base_graph, section=section, seed=seed)
    return _e6_select_candidate(
        bank, target_ratio=float(target_ratio), section=section
    )


def _e6_scalar_oracle_metrics(graph) -> dict[str, float]:
    operator = build_operator(graph.adjacency, aggregation="mean")
    profile = structural_profiles(graph, operator)
    psi = profile["Psi"].to_numpy(float)
    variance = float(np.nanvar(psi))
    mean = float(np.nanmean(psi))
    formula_b = mean / (1.0 + mean * mean + variance)
    formula_risk = (1.0 + variance) / (1.0 + mean * mean + variance)
    if graph.mu is None or graph.sigma is None or np.linalg.norm(graph.mu) == 0:
        return {
            "scalar_formula_b": formula_b,
            "scalar_formula_squared_risk": formula_risk,
            "scalar_empirical_formula_squared_risk": np.nan,
            "scalar_empirical_ols_squared_risk": np.nan,
        }
    design = operator.aggregate(graph.x)
    scale = float(graph.sigma) * np.linalg.norm(graph.mu) * np.sqrt(
        np.maximum(profile["V"].to_numpy(float), 1e-12)
    )
    scalar_signal = (design @ graph.mu) / scale
    targets = graph.y.astype(float)
    empirical_formula = float(np.mean(np.square(targets - formula_b * scalar_signal)))
    denominator = float(np.dot(scalar_signal, scalar_signal))
    ols_b = float(np.dot(scalar_signal, targets) / denominator) if denominator > 0 else 0.0
    empirical_ols = float(np.mean(np.square(targets - ols_b * scalar_signal)))
    return {
        "scalar_formula_b": formula_b,
        "scalar_formula_squared_risk": formula_risk,
        "scalar_empirical_formula_squared_risk": empirical_formula,
        "scalar_empirical_ols_b": ols_b,
        "scalar_empirical_ols_squared_risk": empirical_ols,
    }


def _run_e6_matched(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E6"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    version = int(section.get("intervention_version", 2))
    lambdas = section.get("lambdas", [config["synthetic"]["lambda"]])
    target_ratios = section.get("target_var_psi_ratios", [1.0])
    for replica, lambda_value in product(_replicas(section), lambdas):
        graph_seed = stable_seed(base_seed, f"E6-v{version}-graph", replica, lambda_value)
        split_seed = stable_seed(base_seed, f"E6-v{version}-split", replica, lambda_value)
        base_graph = generate_csbm(
            _base_graph_config(config, seed=graph_seed, lambda_value=float(lambda_value))
        )
        candidate_bank = _e6_candidate_bank(
            base_graph,
            section=section,
            seed=stable_seed(
                base_seed, f"E6-v{version}-rewire-bank", replica, lambda_value
            ),
        )
        for target_ratio in target_ratios:
            graph, candidates, selected = _e6_select_candidate(
                candidate_bank,
                target_ratio=float(target_ratio),
                section=section,
            )
            membership = make_membership(
                graph,
                sampler="uniform",
                unit=str(section.get("membership_unit", "label")),
                train_ratio=float(config["membership"]["train_ratio"]),
                split_seed=split_seed,
                bias_strength=1.0,
                propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
            )
            factors = {
                "experiment": "E6",
                "condition_family": "matched_controlled_heterogeneity",
                "intervention_version": version,
                "graph_replica": replica,
                "lambda": float(lambda_value),
                "target_var_Psi_ratio": float(target_ratio),
            }
            metadata = {
                **factors,
                "pair_id": f"E6-v{version}-{replica}-{lambda_value}",
                "avg_degree_target": float(config["synthetic"]["avg_degree"]),
                "num_nodes": graph.num_nodes,
                **selected,
            }
            condition = condition_id(**factors)

            def factory(
                graph=graph,
                membership=membership,
                metadata=metadata,
                split_seed=split_seed,
                candidates=candidates,
                selected=selected,
                factors=factors,
                target_ratio=target_ratio,
            ):
                tables = evaluate_graph_condition(
                    graph,
                    membership,
                    query_protocol="full_symmetric",
                    condition_metadata=metadata,
                    attack_seed=stable_seed(split_seed, "attack", target_ratio),
                    **eval_kwargs,
                )
                for key, value in _e6_scalar_oracle_metrics(graph).items():
                    tables["trial_metrics"][key] = value
                usable = bool(selected["candidate_feasible"])
                tables["trial_metrics"]["intervention_valid_for_causal_comparison"] = usable
                candidate_table = candidates.copy()
                for key, value in factors.items():
                    candidate_table[key] = value
                tables["rewire_candidates"] = candidate_table
                decision = "SUPPORTED" if usable else "INCONCLUSIVE_NO_FEASIBLE_INTERVENTION"
                extra = pd.DataFrame(
                    [
                        {
                            **metadata,
                            "check_id": "E6_matched_nuisance_and_dose",
                            "estimate": selected["candidate_selection_score"],
                            "criterion": "pre-outcome candidate satisfies dose and all nuisance tolerances",
                            "decision": decision,
                        }
                    ]
                )
                tables["scientific_checks"] = pd.concat(
                    [tables["scientific_checks"], extra], ignore_index=True
                )
                return tables

            _write_or_skip(
                artifacts, "E6", condition, metadata, factory, resume=resume, dry_run=dry_run
            )


def run_e6(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E6"]
    if int(section.get("intervention_version", 1)) >= 2:
        _run_e6_matched(config, artifacts, resume=resume, dry_run=dry_run)
    else:
        _run_e6_legacy(config, artifacts, resume=resume, dry_run=dry_run)


def run_e7(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E7"]
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    for replica, split_replica, sampler in product(
        _replicas(section), _replicas(section, "split_replicas"), section.get("samplers", ["uniform", "profile_biased"])
    ):
        graph_seed = stable_seed(base_seed, "E7-graph", replica)
        split_seed = stable_seed(base_seed, "E7-split", replica, split_replica, sampler)
        graph = generate_csbm(_base_graph_config(config, seed=graph_seed))
        membership = make_membership(
            graph,
            sampler=str(sampler),
            unit=str(section.get("membership_unit", "label")),
            train_ratio=float(config["membership"]["train_ratio"]),
            split_seed=split_seed,
            bias_strength=float(config["membership"].get("bias_strength", 2.0)),
            propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
        )
        metadata = {
            "experiment": "E7",
            "condition_family": "profile_observability",
            "graph_replica": replica,
            "split_replica": split_replica,
            "sampler": sampler,
            "lambda": float(config["synthetic"]["lambda"]),
            "avg_degree_target": float(config["synthetic"]["avg_degree"]),
            "num_nodes": graph.num_nodes,
        }
        condition = condition_id(**metadata)

        def factory(graph=graph, membership=membership, metadata=metadata, split_seed=split_seed):
            tables = evaluate_graph_condition(
                graph,
                membership,
                query_protocol="full_symmetric",
                condition_metadata=metadata,
                attack_seed=stable_seed(split_seed, "attack"),
                **eval_kwargs,
            )
            node = tables["node_records"]
            proxy_columns = [
                "proxy_feature_cosine",
                "proxy_neighbor_feature_dispersion",
                "proxy_crossfit_prediction_agreement",
                "proxy_target_prediction_agreement",
            ]
            correlation_rows = []
            for column in proxy_columns:
                valid = np.isfinite(node[column]) & np.isfinite(node["Psi"])
                pearson = stats.pearsonr(node.loc[valid, column], node.loc[valid, "Psi"]).statistic if valid.sum() > 2 else np.nan
                spearman = stats.spearmanr(node.loc[valid, column], node.loc[valid, "Psi"]).statistic if valid.sum() > 2 else np.nan
                correlation_rows.append(
                    {**metadata, "proxy": column, "pearson_with_Psi": pearson, "spearman_with_Psi": spearman, "n": int(valid.sum())}
                )
            tables["profile_proxy_metrics"] = pd.DataFrame(correlation_rows)
            trial = tables["trial_metrics"]
            trial["incremental_oracle_joint_advantage"] = (
                trial["classifier_joint_oracle_loss_ks_advantage"] - trial["classifier_loss_only_ks_advantage"]
            )
            trial["incremental_practical_joint_advantage"] = (
                trial["classifier_joint_practical_loss_ks_advantage"] - trial["classifier_loss_only_ks_advantage"]
            )
            return tables

        _write_or_skip(artifacts, "E7", condition, metadata, factory, resume=resume, dry_run=dry_run)


def run_e9(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    section = config["experiments"]["E9"]
    if not section.get("enabled", True):
        return
    base_seed = int(config["seed"])
    eval_kwargs = _evaluation_kwargs(config, section)
    data_root = Path(section.get("data_root", "data"))
    for dataset, label_mode in product(section.get("datasets", ["cora", "chameleon"]), section.get("label_modes", ["binary_top2", "multiclass"])):
        try:
            graph = load_real_graph(str(dataset), data_root, label_mode=str(label_mode))
        except (FileNotFoundError, ValueError, NotADirectoryError) as exc:
            metadata = {"experiment": "E9", "dataset": dataset, "label_mode": label_mode, "status": "skipped", "reason": str(exc)}
            condition = condition_id(**metadata)
            _write_or_skip(
                artifacts,
                "E9",
                condition,
                metadata,
                lambda metadata=metadata: {"skipped_conditions": pd.DataFrame([metadata])},
                resume=resume,
                dry_run=dry_run,
            )
            continue
        max_feature_dim = section.get("max_feature_dim")
        if max_feature_dim is not None and graph.num_features > int(max_feature_dim):
            projector = GaussianRandomProjection(
                n_components=int(max_feature_dim),
                random_state=stable_seed(base_seed, "E9-projection", dataset, label_mode),
            )
            projected = np.asarray(projector.fit_transform(graph.x), dtype=np.float64)
            graph = replace(
                graph,
                x=projected,
                metadata={
                    **graph.metadata,
                    "original_feature_dim": graph.num_features,
                    "feature_projection": "gaussian_random_projection",
                    "projected_feature_dim": int(max_feature_dim),
                    "projection_seed": stable_seed(base_seed, "E9-projection", dataset, label_mode),
                },
            )
        for split_replica, sampler, unit, protocol in product(
            _replicas(section, "split_replicas"),
            section.get("samplers", ["uniform", "snowball"]),
            section.get("membership_units", ["label", "node"]),
            section.get("query_protocols", ["full_symmetric"]),
        ):
            split_seed = stable_seed(base_seed, "E9", dataset, label_mode, split_replica, sampler)
            membership = make_membership(
                graph,
                sampler=str(sampler),
                unit=str(unit),
                train_ratio=float(config["membership"]["train_ratio"]),
                split_seed=split_seed,
                bias_strength=float(config["membership"].get("bias_strength", 2.0)),
                propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
            )
            metadata = {
                "experiment": "E9",
                "condition_family": "real_graphs",
                "dataset": dataset,
                "label_mode": label_mode,
                "split_replica": split_replica,
                "sampler": sampler,
                "membership_unit": unit,
                "query_protocol": protocol,
                "num_nodes": graph.num_nodes,
                "num_classes": int(np.unique(graph.y).size),
            }
            condition = condition_id(**metadata)

            def factory(graph=graph, membership=membership, metadata=metadata, split_seed=split_seed, protocol=protocol):
                tables = evaluate_graph_condition(
                    graph,
                    membership,
                    query_protocol=str(protocol),
                    condition_metadata=metadata,
                    attack_seed=stable_seed(split_seed, "attack"),
                    **eval_kwargs,
                )
                node = tables["node_records"]
                blocks = node["block_id"].to_numpy()
                for metric_key in ("auc", "ks_advantage"):
                    try:
                        ci = cluster_bootstrap_metric(
                            node["logistic_loss"].to_numpy(),
                            node["membership"].to_numpy(),
                            blocks,
                            metric_key=metric_key,
                            lower_is_member=True,
                            n_bootstrap=int(config["statistics"].get("bootstrap_replicates", 500)),
                            seed=stable_seed(split_seed, "bootstrap", metric_key),
                        )
                        row = {**metadata, "observation": "logistic_loss", **ci}
                        tables["bootstrap_ci"] = pd.concat(
                            [tables.get("bootstrap_ci", pd.DataFrame()), pd.DataFrame([row])], ignore_index=True
                        )
                    except (ValueError, RuntimeError):
                        pass
                return tables

            _write_or_skip(artifacts, "E9", condition, metadata, factory, resume=resume, dry_run=dry_run)


def _bootstrap_mean_ci(values: np.ndarray, n_bootstrap: int, seed: int, confidence: float = 0.95) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(n_bootstrap, values.size))
    means = values[draws].mean(axis=1)
    alpha = (1 - confidence) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return float(low), float(high)


_E8_UNCERTAINTY_SEMANTICS_VERSION = 2

_E8_TRIAL_COLUMNS = (
    "experiment",
    "graph_replica",
    "graph_id",
    "split_id",
    "mask_replica",
    "membership_unit",
    "classifier_variant",
    "num_nodes",
)

_E8_NODE_COLUMNS = (
    "experiment",
    "graph_replica",
    "graph_id",
    "split_id",
    "mask_replica",
    "membership_unit",
    "classifier_variant",
    "block_id",
    "logistic_loss",
    "membership",
)


def _load_e8_source_trials(
    artifacts: RunArtifacts,
    source: str,
    metric: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read narrow trial rows from one source experiment, never the run aggregate."""

    frames: list[pd.DataFrame] = []
    audit = {
        "completed_source_conditions": 0,
        "trial_rows": 0,
        "estimated_source_node_rows": 0,
    }
    source_root = artifacts.condition_root / source
    for success_path in sorted(source_root.glob("*/_SUCCESS.json")):
        audit["completed_source_conditions"] += 1
        condition_dir = success_path.parent
        condition_path = condition_dir / "condition.json"
        trial_path = condition_dir / "trial_metrics.csv.gz"
        node_path = condition_dir / "node_records.csv.gz"
        missing_paths = [
            str(path.name)
            for path in (condition_path, trial_path, node_path)
            if not path.exists()
        ]
        if missing_paths:
            raise RuntimeError(
                f"E8 source condition {condition_dir} is marked complete but is missing "
                f"required artifacts: {missing_paths}"
            )
        with condition_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        header = pd.read_csv(trial_path, nrows=0).columns
        available = set(header) | set(metadata)
        if metric not in available:
            raise RuntimeError(
                f"E8 metric {metric!r} is absent from trial metrics and metadata for "
                f"source condition {condition_dir}"
            )
        requested = {*_E8_TRIAL_COLUMNS, metric}
        usecols = [column for column in header if column in requested]
        frame = pd.read_csv(trial_path, usecols=usecols, low_memory=False)
        for column in requested:
            if column not in frame and column in metadata:
                frame[column] = metadata[column]
        if "experiment" not in frame:
            frame["experiment"] = metadata.get("experiment", source)
        frame = frame[frame["experiment"].astype(str) == source].copy()
        if len(frame) != 1:
            raise RuntimeError(
                f"E8 expects one source trial row per condition, but {condition_dir} "
                f"contains {len(frame)} rows for experiment {source!r}"
            )
        if "num_nodes" not in frame:
            raise RuntimeError(
                f"E8 source condition {condition_dir} lacks num_nodes, which is required "
                "to define the node-IID pseudo-replication audit without loading all nodes"
            )
        num_nodes = float(frame["num_nodes"].iloc[0])
        if not np.isfinite(num_nodes) or num_nodes < 1 or not num_nodes.is_integer():
            raise RuntimeError(
                f"E8 source condition {condition_dir} has invalid num_nodes={num_nodes!r}"
            )
        frame["num_nodes"] = int(num_nodes)
        frame["_source_condition"] = condition_dir.name
        frame["_node_path"] = str(node_path)
        frames.append(frame)
        audit["trial_rows"] += 1
        audit["estimated_source_node_rows"] += int(num_nodes)
    if not frames:
        return pd.DataFrame(), audit
    return pd.concat(frames, ignore_index=True, sort=False), audit


def _select_e8_cluster_trials(trials: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Round-robin source panels across independent graphs before reusing a graph."""

    if limit <= 0 or trials.empty:
        return trials.iloc[0:0].copy()
    graph_column = "graph_replica" if "graph_replica" in trials else "graph_id"
    ordering = [
        column
        for column in (
            "membership_unit",
            "classifier_variant",
            "mask_replica",
            "split_id",
            "_source_condition",
        )
        if column in trials
    ]
    panels_by_graph = [
        (graph_key, panel.sort_values(ordering, kind="stable") if ordering else panel)
        for graph_key, panel in trials.groupby(
            graph_column, dropna=False, observed=True, sort=True
        )
    ]
    selected_indices: list[int] = []
    max_rounds = max(len(panel) for _, panel in panels_by_graph)
    for round_index in range(max_rounds):
        for graph_position, (_, panel) in enumerate(panels_by_graph):
            if round_index >= len(panel) or len(selected_indices) >= min(limit, len(trials)):
                continue
            position = (graph_position + round_index) % len(panel)
            selected_indices.append(int(panel.index[position]))
        if len(selected_indices) >= min(limit, len(trials)):
            break
    selected = trials.loc[selected_indices].copy()
    selected["cluster_selection_order"] = np.arange(len(selected), dtype=int)
    return selected


def _load_e8_cluster_nodes(selected_trials: pd.DataFrame) -> pd.DataFrame:
    """Load node observations only for the preregistered cluster-CI audit panels."""

    if selected_trials.empty:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    hard_columns = {
        "graph_replica",
        "graph_id",
        "split_id",
        "membership_unit",
        "block_id",
        "logistic_loss",
        "membership",
    }
    requested = set(_E8_NODE_COLUMNS)
    for _, trial in selected_trials.sort_values("cluster_selection_order").iterrows():
        node_path = Path(str(trial["_node_path"]))
        header = pd.read_csv(node_path, nrows=0).columns
        available = set(header) | set(trial.index)
        missing = sorted(hard_columns - available)
        if missing:
            raise RuntimeError(
                f"E8 cluster source {node_path.parent} is missing required node columns: "
                f"{missing}"
            )
        usecols = [column for column in header if column in requested]
        frame = pd.read_csv(node_path, usecols=usecols, low_memory=False)
        for column in requested:
            if column not in frame and column in trial.index and pd.notna(trial[column]):
                frame[column] = trial[column]
        expected_rows = int(trial["num_nodes"])
        if len(frame) != expected_rows:
            raise RuntimeError(
                f"E8 source {node_path} has {len(frame)} node rows; expected {expected_rows}"
            )
        frame["cluster_selection_order"] = int(trial["cluster_selection_order"])
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def _hierarchical_graph_mask_estimates(
    graph_ids: np.ndarray,
    values_by_graph: dict[Any, np.ndarray],
    *,
    sample_size: int,
    n_bootstrap: int,
    seed: int,
) -> np.ndarray:
    """Vectorized graph-then-within-graph bootstrap with the original law."""

    rng = np.random.default_rng(seed)
    graph_ids = np.asarray(graph_ids)
    outer = rng.integers(0, graph_ids.size, size=(n_bootstrap, sample_size))
    arrays = [np.asarray(values_by_graph[graph_id], dtype=float) for graph_id in graph_ids]
    lengths = {values.size for values in arrays}
    if not arrays or 0 in lengths:
        raise ValueError("every selected graph must have at least one trial value")
    if len(lengths) == 1:
        values = np.stack(arrays)
        within_size = values.shape[1]
        inner = rng.integers(
            0,
            within_size,
            size=(n_bootstrap, sample_size, within_size),
        )
        sampled = values[outer[..., None], inner]
        return sampled.mean(axis=(1, 2))

    flat_outer = outer.ravel()
    flat_means = np.empty(flat_outer.size, dtype=float)
    for graph_position, values in enumerate(arrays):
        positions = np.flatnonzero(flat_outer == graph_position)
        draws = rng.integers(0, values.size, size=(positions.size, values.size))
        flat_means[positions] = values[draws].mean(axis=1)
    return flat_means.reshape(n_bootstrap, sample_size).mean(axis=1)


def _node_iid_graph_value_estimates(
    graph_values: np.ndarray,
    node_counts: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> np.ndarray:
    """Exact node-IID bootstrap law after collapsing repeated graph values."""

    values = np.asarray(graph_values, dtype=float)
    counts = np.asarray(node_counts, dtype=np.int64)
    if values.shape != counts.shape or values.ndim != 1:
        raise ValueError("graph_values and node_counts must be equal-length vectors")
    if np.any(counts < 0) or counts.sum() < 1:
        raise ValueError("node_counts must be nonnegative with a positive total")
    total = int(counts.sum())
    probabilities = counts.astype(float) / total
    rng = np.random.default_rng(seed)
    bootstrap_counts = rng.multinomial(total, probabilities, size=n_bootstrap)
    return bootstrap_counts @ values / total


def _expected_e8_source_conditions(config: dict[str, Any], source: str) -> int | None:
    if source != "E3" or "E3" not in config.get("experiments", {}):
        return None
    source_section = config["experiments"]["E3"]
    return int(
        len(list(_replicas(source_section)))
        * len(list(_replicas(source_section, "mask_replicas")))
        * len(source_section.get("membership_units", ["label", "node"]))
    )


def run_e8(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    """Audit grouped CIs and their Monte-Carlo coverage using completed trials."""

    section = config["experiments"]["E8"]
    if dry_run:
        print("[dry-run] E8 uses narrow condition-level records from its configured source")
        return
    source = str(section.get("source_experiment", "E3"))
    metric = str(section.get("metric", "attack_logistic_loss_auc"))
    factors = {
        "experiment": "E8",
        "condition_family": "dependence_aware_uncertainty",
        "source_experiment": source,
        "metric": metric,
    }
    metadata = {
        **factors,
        "uncertainty_semantics_version": _E8_UNCERTAINTY_SEMANTICS_VERSION,
        "coverage_estimand": "group-specific mean over independent graph replicas",
        "cluster_panel_selection": "graph-balanced round-robin",
        "node_iid_bootstrap": "exact multinomial collapse of repeated graph values",
    }
    condition = condition_id(**factors)
    if resume and artifacts.is_complete(
        "E8",
        condition,
        {"uncertainty_semantics_version": _E8_UNCERTAINTY_SEMANTICS_VERSION},
    ):
        return

    trial_source, source_audit = _load_e8_source_trials(artifacts, source, metric)
    if trial_source.empty:
        raise RuntimeError(f"E8 found no completed source conditions for {source!r}")
    expected_source_conditions = _expected_e8_source_conditions(config, source)
    if (
        expected_source_conditions is not None
        and source_audit["completed_source_conditions"] != expected_source_conditions
    ):
        raise RuntimeError(
            f"E8 source preflight found {source_audit['completed_source_conditions']} "
            f"completed {source} conditions, but the config implies "
            f"{expected_source_conditions}. Complete the source stage before uncertainty."
        )
    required_trial_columns = {metric, "num_nodes"}
    if "graph_replica" not in trial_source and "graph_id" not in trial_source:
        required_trial_columns.add("graph_replica or graph_id")
    missing_trial_columns = sorted(
        column for column in required_trial_columns if column not in trial_source
    )
    if missing_trial_columns:
        raise RuntimeError(
            f"E8 source trials are missing required columns: {missing_trial_columns}"
        )
    print(
        "E8 source loader: "
        f"{source_audit['completed_source_conditions']} conditions, "
        f"{source_audit['trial_rows']} trial rows, "
        f"{source_audit['estimated_source_node_rows']} represented node rows"
    )

    # Graph is the independent primary unit. Mask/split replicates are first
    # averaged inside each graph by paired_replicate_bootstrap's grouping.
    pair_columns = ["graph_replica"] if "graph_replica" in trial_source else ["graph_id"]
    group_columns = [column for column in ("membership_unit", "classifier_variant") if column in trial_source]
    grouped_ci = paired_replicate_bootstrap(
        trial_source,
        metric,
        pair_columns=pair_columns,
        group_columns=group_columns or None,
        n_bootstrap=int(section.get("bootstrap_replicates", 500)),
        seed=stable_seed(int(config["seed"]), "E8-grouped"),
    )
    grouped_ci.insert(0, "experiment", "E8")
    grouped_ci["method"] = "graph_replica_bootstrap"

    max_cluster_conditions = int(section.get("cluster_conditions", 20))
    selected_cluster_trials = _select_e8_cluster_trials(
        trial_source, max_cluster_conditions
    )
    node_source = _load_e8_cluster_nodes(selected_cluster_trials)
    cluster_graph_column = (
        "graph_replica" if "graph_replica" in selected_cluster_trials else "graph_id"
    )
    print(
        "E8 cluster audit: "
        f"{len(selected_cluster_trials)} panels across "
        f"{selected_cluster_trials[cluster_graph_column].nunique()} independent graphs; "
        f"{len(node_source)} loaded node rows"
    )
    cluster_rows: list[dict[str, Any]] = []
    cluster_group_columns = [
        column
        for column in (
            "cluster_selection_order",
            "graph_replica",
            "graph_id",
            "split_id",
            "membership_unit",
            "classifier_variant",
        )
        if column in node_source
    ]
    cluster_groups = (
        node_source.groupby(cluster_group_columns, dropna=False, observed=True, sort=True)
        if not node_source.empty
        else []
    )
    for cluster_index, (keys, panel) in enumerate(cluster_groups, start=1):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        group_metadata = dict(zip(cluster_group_columns, key_values))
        if panel["block_id"].nunique() < 2:
            continue
        for metric_key in ("auc", "ks_advantage"):
            try:
                ci = cluster_bootstrap_metric(
                    panel["logistic_loss"].to_numpy(float),
                    panel["membership"].to_numpy(int),
                    panel["block_id"].to_numpy(),
                    metric_key=metric_key,
                    lower_is_member=True,
                    n_bootstrap=int(section.get("bootstrap_replicates", 500)),
                    seed=stable_seed(
                        int(config["seed"]),
                        "E8-cluster-v2",
                        *key_values,
                        metric_key,
                    ),
                )
            except (ValueError, RuntimeError):
                continue
            cluster_rows.append(
                {
                    "experiment": "E8",
                    "method": "within_graph_block_bootstrap",
                    **group_metadata,
                    **ci,
                }
            )
        if cluster_index % 5 == 0 or cluster_index == len(selected_cluster_trials):
            print(
                "E8 cluster bootstrap progress: "
                f"{cluster_index}/{len(selected_cluster_trials)} panels"
            )
    bootstrap_ci = pd.concat([grouped_ci, pd.DataFrame(cluster_rows)], ignore_index=True, sort=False)
    bootstrap_ci["source_experiment"] = source
    bootstrap_ci["source_metric"] = metric
    bootstrap_ci["uncertainty_semantics_version"] = _E8_UNCERTAINTY_SEMANTICS_VERSION

    # Coverage pseudo-study: the many-graph mean is Monte-Carlo truth. Each
    # meta-sample compares graph-level resampling with an invalid node-IID CI.
    coverage_rows: list[dict[str, Any]] = []
    if group_columns:
        coverage_groups: Any = trial_source.groupby(
            group_columns[0] if len(group_columns) == 1 else group_columns,
            dropna=False,
            observed=True,
            sort=True,
        )
    else:
        coverage_groups = [((), trial_source)]
    coverage_strata = (
        int(trial_source.groupby(group_columns, dropna=False, observed=True).ngroups)
        if group_columns
        else 1
    )
    print(
        "E8 coverage pseudo-study: "
        f"{coverage_strata} strata, {int(section.get('coverage_repeats', 20))} "
        f"meta-repeats, {int(section.get('bootstrap_replicates', 500))} bootstrap draws"
    )
    for coverage_keys, coverage_trials in coverage_groups:
        if "graph_replica" not in coverage_trials or coverage_trials["graph_replica"].nunique() < 4:
            continue
        key_values = coverage_keys if isinstance(coverage_keys, tuple) else (coverage_keys,)
        coverage_metadata = dict(zip(group_columns, key_values)) if group_columns else {}
        truth_by_graph = coverage_trials.groupby("graph_replica", as_index=False)[metric].mean()
        truth = float(truth_by_graph[metric].mean())
        graph_ids = truth_by_graph["graph_replica"].to_numpy()
        sample_size = min(int(section.get("coverage_graphs", 5)), max(2, graph_ids.size // 2))
        meta_repeats = int(section.get("coverage_repeats", 20))
        n_bootstrap = int(section.get("bootstrap_replicates", 500))
        seed_parts = tuple(coverage_metadata.get(column) for column in group_columns)
        rng = np.random.default_rng(
            stable_seed(int(config["seed"]), "E8-coverage-v2", *seed_parts)
        )
        source_node_counts = coverage_trials.groupby("graph_replica")["num_nodes"].sum()
        for repeat in range(meta_repeats):
            selected = rng.choice(graph_ids, size=sample_size, replace=False)
            graph_values = truth_by_graph.set_index("graph_replica").loc[selected, metric].to_numpy(float)
            graph_low, graph_high = _bootstrap_mean_ci(
                graph_values,
                n_bootstrap,
                stable_seed(int(config["seed"]), "graph-ci-v2", *seed_parts, repeat),
            )
            selected_trials = coverage_trials[coverage_trials["graph_replica"].isin(selected)]
            split_values = selected_trials[metric].to_numpy(float)
            split_low, split_high = _bootstrap_mean_ci(
                split_values,
                n_bootstrap,
                stable_seed(int(config["seed"]), "split-ci-v2", *seed_parts, repeat),
            )
            values_by_graph = {
                graph_id: selected_trials.loc[
                    selected_trials["graph_replica"] == graph_id, metric
                ].to_numpy(float)
                for graph_id in selected
            }
            hierarchical_estimates = _hierarchical_graph_mask_estimates(
                selected,
                values_by_graph,
                sample_size=sample_size,
                n_bootstrap=n_bootstrap,
                seed=stable_seed(
                    int(config["seed"]),
                    "hierarchical-ci-v2",
                    *seed_parts,
                    repeat,
                ),
            )
            hierarchical_low, hierarchical_high = np.quantile(
                hierarchical_estimates, [0.025, 0.975]
            )
            # Invalid node-IID CI for the same average-graph estimand: repeat
            # each graph-level metric once per source node, then resample nodes.
            # Multinomial graph counts are exactly the same empirical bootstrap
            # law without materializing or redrawing the repeated node vector.
            selected_node_counts = source_node_counts.reindex(selected).to_numpy(np.int64)
            if np.all(selected_node_counts > 0):
                node_estimates = _node_iid_graph_value_estimates(
                    graph_values,
                    selected_node_counts,
                    n_bootstrap=n_bootstrap,
                    seed=stable_seed(
                        int(config["seed"]), "node-ci-v2", *seed_parts, repeat
                    ),
                )
                node_low, node_high = np.quantile(node_estimates, [0.025, 0.975])
            else:
                node_low = node_high = np.nan
            coverage_rows.extend(
                [
                    {**metadata, **coverage_metadata, "repeat": repeat, "method": "graph_level", "truth": truth, "ci_low": graph_low, "ci_high": graph_high, "covered": graph_low <= truth <= graph_high, "sample_graphs": sample_size},
                    {**metadata, **coverage_metadata, "repeat": repeat, "method": "split_as_independent", "truth": truth, "ci_low": split_low, "ci_high": split_high, "covered": split_low <= truth <= split_high, "sample_graphs": sample_size},
                    {**metadata, **coverage_metadata, "repeat": repeat, "method": "hierarchical_graph_then_mask", "truth": truth, "ci_low": hierarchical_low, "ci_high": hierarchical_high, "covered": bool(hierarchical_low <= truth <= hierarchical_high), "sample_graphs": sample_size},
                    {**metadata, **coverage_metadata, "repeat": repeat, "method": "naive_node_iid", "truth": truth, "ci_low": node_low, "ci_high": node_high, "covered": bool(node_low <= truth <= node_high) if np.isfinite(node_low) else False, "sample_graphs": sample_size},
                ]
            )
    coverage = pd.DataFrame(coverage_rows)
    source_audit_table = pd.DataFrame(
        [
            {
                **metadata,
                **source_audit,
                "expected_source_conditions": expected_source_conditions,
                "loaded_cluster_conditions": int(len(selected_cluster_trials)),
                "loaded_cluster_node_rows": int(len(node_source)),
                "cluster_graph_replicas": int(
                    selected_cluster_trials[
                        "graph_replica" if "graph_replica" in selected_cluster_trials else "graph_id"
                    ].nunique()
                ),
            }
        ]
    )
    panel_audit_columns = [
        column
        for column in (
            "cluster_selection_order",
            "_source_condition",
            "graph_replica",
            "graph_id",
            "split_id",
            "mask_replica",
            "membership_unit",
            "classifier_variant",
            "num_nodes",
        )
        if column in selected_cluster_trials
    ]
    cluster_panel_audit = selected_cluster_trials[panel_audit_columns].copy()
    cluster_panel_audit.insert(0, "experiment", "E8")
    cluster_panel_audit["source_experiment"] = source
    cluster_panel_audit["uncertainty_semantics_version"] = _E8_UNCERTAINTY_SEMANTICS_VERSION
    artifacts.write_condition(
        "E8",
        condition,
        {
            "bootstrap_ci": bootstrap_ci,
            "bootstrap_coverage": coverage,
            "uncertainty_source_audit": source_audit_table,
            "uncertainty_cluster_panels": cluster_panel_audit,
        },
        metadata,
    )


def run_e11(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    """Paired architecture transfer across linear CE, GCN, GraphSAGE and FAGCN."""

    section = config["experiments"]["E11"]
    base_seed = int(config["seed"])
    version = int(section.get("model_semantics_version", 1))
    graph_cache: dict[tuple[Any, ...], Any] = {}
    membership_cache: dict[tuple[Any, ...], Any] = {}
    for replica, split_replica, num_nodes, lambda_value, degree, unit, sampler, family, model_replica in product(
        _replicas(section),
        _replicas(section, "split_replicas"),
        section.get("num_nodes", [config["synthetic"]["num_nodes"]]),
        section.get("lambdas", [config["synthetic"]["lambda"]]),
        section.get("degrees", [config["synthetic"]["avg_degree"]]),
        section.get("membership_units", ["label", "node"]),
        section.get("samplers", ["uniform"]),
        section.get("models", ["linear_ce", "gcn", "graphsage", "fagcn"]),
        range(int(section.get("model_replicas", 1))),
    ):
        graph_seed = stable_seed(
            base_seed, f"E11-v{version}-graph", replica, num_nodes, lambda_value, degree
        )
        split_seed = stable_seed(
            base_seed,
            f"E11-v{version}-split",
            replica,
            split_replica,
            num_nodes,
            lambda_value,
            degree,
            sampler,
        )
        model_seed = stable_seed(
            base_seed,
            f"E11-v{version}-model",
            replica,
            split_replica,
            family,
            model_replica,
        )
        graph_key = (replica, int(num_nodes), float(lambda_value), float(degree))
        graph = graph_cache.get(graph_key)
        if graph is None:
            graph = generate_csbm(
                _base_graph_config(
                    config,
                    seed=graph_seed,
                    num_nodes=int(num_nodes),
                    lambda_value=float(lambda_value),
                    avg_degree=float(degree),
                )
            )
            graph_cache[graph_key] = graph
        membership_key = (
            graph_key,
            split_replica,
            str(sampler),
            str(unit),
        )
        membership = membership_cache.get(membership_key)
        if membership is None:
            membership = make_membership(
                graph,
                sampler=str(sampler),
                unit=str(unit),
                train_ratio=float(config["membership"]["train_ratio"]),
                split_seed=split_seed,
                bias_strength=float(config["membership"].get("bias_strength", 1.5)),
                propensity_mc_draws=int(config["membership"].get("propensity_mc_draws", 256)),
            )
            membership_cache[membership_key] = membership
        model_settings = dict(section.get("training", {}))
        model_settings.update(section.get("model_overrides", {}).get(str(family), {}))
        spec = NeuralModelSpec(
            family=str(family),
            hidden_dim=int(model_settings.get("hidden_dim", 64)),
            epochs=int(model_settings.get("epochs", 200)),
            learning_rate=float(model_settings.get("learning_rate", 0.01)),
            weight_decay=float(model_settings.get("weight_decay", 5e-4)),
            dropout=float(model_settings.get("dropout", 0.5)),
            device=str(model_settings.get("device", "cpu")),
            determinism=str(model_settings.get("determinism", "strict")),
        )
        factors = {
            "experiment": "E11",
            "condition_family": "architecture_transfer",
            "model_semantics_version": version,
            "graph_replica": replica,
            "split_replica": split_replica,
            "model_replica": model_replica,
            "num_nodes": int(num_nodes),
            "lambda": float(lambda_value),
            "avg_degree_target": float(degree),
            "membership_unit": str(unit),
            "sampler": str(sampler),
            "model_family": str(family),
            "hidden_dim": spec.hidden_dim,
            "epochs": spec.epochs,
            "learning_rate": spec.learning_rate,
            "weight_decay": spec.weight_decay,
            "dropout": spec.dropout,
            "device": spec.device,
        }
        metadata = {
            **factors,
            "neural_reproducibility_version": NEURAL_REPRODUCIBILITY_VERSION,
            "determinism_policy": spec.determinism,
            "query_protocol": "full_symmetric",
            "utility_margin_above_chance": float(
                section.get("utility_margin_above_chance", 0.05)
            ),
            "graph_seed": graph_seed,
            "membership_seed": split_seed,
            "model_seed": model_seed,
        }
        condition = condition_id(**factors)

        def factory(
            graph=graph,
            membership=membership,
            spec=spec,
            metadata=metadata,
            model_seed=model_seed,
            split_seed=split_seed,
            family=family,
            model_replica=model_replica,
        ):
            return evaluate_architecture_condition(
                graph,
                membership,
                spec,
                condition_metadata=metadata,
                model_seed=model_seed,
                attack_seed=stable_seed(split_seed, "E11-attack", model_replica),
                attack_repeats=int(config["statistics"].get("attack_repeats", 3)),
                bootstrap_blocks=int(config["statistics"].get("blocks", 20)),
                auxiliary_ridge=float(config["model"].get("ridge", 0.1)),
            )

        _write_or_skip(
            artifacts, "E11", condition, metadata, factory, resume=resume, dry_run=dry_run
        )


_E10_DEFAULT_PROFILE_SETS = {
    "oracle_structural": ["Psi", "H", "V", "log_degree"],
    "public_proxy": [
        "log_proxy_degree",
        "proxy_feature_cosine",
        "log_proxy_neighbor_feature_dispersion",
    ],
    "label_assisted_proxy": [
        "log_proxy_degree",
        "proxy_feature_cosine",
        "log_proxy_neighbor_feature_dispersion",
        "proxy_crossfit_prediction_agreement",
    ],
}

_E10_CONDITION_COLUMNS = (
    "experiment",
    "graph_id",
    "split_id",
    "graph_replica",
    "split_replica",
    "membership_unit",
    "sampler",
    "query_protocol",
    "classifier_variant",
    "lambda",
    "avg_degree_target",
    "dataset",
    "label_mode",
    "model_family",
)

_E10_DERIVED_PROFILE_INPUTS = {
    "log_degree": "degree",
    "log_proxy_degree": "proxy_degree",
    "log_proxy_neighbor_feature_dispersion": "proxy_neighbor_feature_dispersion",
}


def _allowed_values(values: Any) -> list[Any]:
    if isinstance(values, (list, tuple, set)):
        return list(values)
    return [values]


def _e10_metadata_can_match(
    metadata: dict[str, Any],
    filters: dict[str, Any],
    *,
    primary_protocol_only: bool,
) -> bool:
    """Reject a source condition only when its metadata proves it ineligible."""

    if (
        primary_protocol_only
        and "query_protocol" in metadata
        and metadata["query_protocol"] != "full_symmetric"
    ):
        return False
    return all(
        column not in metadata or metadata[column] in _allowed_values(allowed)
        for column, allowed in filters.items()
    )


def _load_e10_source_nodes(
    artifacts: RunArtifacts,
    section: dict[str, Any],
    profile_sets: dict[str, list[str]],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load only preregistered E10 source panels from condition-level artifacts.

    Reading the run-wide ``node_records`` aggregate materializes every E1--E11
    node and its union schema before E10 can filter it.  The relevant E7/E11
    panels are condition-level files, so metadata prefiltering bounds memory by
    the actual adjustment sample instead of the size of the entire run.
    """

    sources = [str(value) for value in section.get("source_experiments", ["E7"])]
    source_filters = section.get("source_filters", {})
    primary_only = bool(section.get("primary_protocol_only", True))
    observations = [str(value) for value in section.get("observations", ["logistic_loss"])]

    required_columns = {
        *_E10_CONDITION_COLUMNS,
        "node_id",
        "membership",
        "class_label",
        "block_id",
        "propensity",
        *observations,
    }
    for covariates in profile_sets.values():
        for column in covariates:
            required_columns.add(_E10_DERIVED_PROFILE_INPUTS.get(column, column))
    for filters in source_filters.values():
        required_columns.update(str(column) for column in filters)

    frames: list[pd.DataFrame] = []
    audit = {
        "completed_source_conditions": 0,
        "metadata_prefiltered_conditions": 0,
        "conditions_with_node_records": 0,
        "selected_conditions": 0,
        "selected_rows": 0,
    }
    for source in sources:
        filters = source_filters.get(source, {})
        source_root = artifacts.condition_root / source
        for success_path in sorted(source_root.glob("*/_SUCCESS.json")):
            audit["completed_source_conditions"] += 1
            condition_dir = success_path.parent
            condition_path = condition_dir / "condition.json"
            node_path = condition_dir / "node_records.csv.gz"
            if not condition_path.exists() or not node_path.exists():
                continue
            with condition_path.open("r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            if not _e10_metadata_can_match(
                metadata,
                filters,
                primary_protocol_only=primary_only,
            ):
                audit["metadata_prefiltered_conditions"] += 1
                continue

            audit["conditions_with_node_records"] += 1
            header = pd.read_csv(node_path, nrows=0).columns
            available = set(header) | set(metadata)
            missing_filters = sorted(set(filters) - available)
            if missing_filters:
                raise RuntimeError(
                    f"E10 source {condition_dir} cannot apply filters; missing columns "
                    f"in both condition metadata and node records: {missing_filters}"
                )
            if primary_only and "query_protocol" not in available:
                raise RuntimeError(
                    f"E10 source {condition_dir} cannot enforce primary_protocol_only; "
                    "query_protocol is absent from condition metadata and node records"
                )
            usecols = [column for column in header if column in required_columns]
            frame = pd.read_csv(node_path, usecols=usecols, low_memory=False)
            for column in required_columns:
                if column not in frame and column in metadata:
                    frame[column] = metadata[column]
            if "experiment" not in frame:
                frame["experiment"] = metadata.get("experiment", source)
            frame = frame[frame["experiment"].astype(str) == source]

            if primary_only:
                if "query_protocol" not in frame:
                    frame = frame.iloc[0:0]
                else:
                    frame = frame[frame["query_protocol"] == "full_symmetric"]
            for column, allowed in filters.items():
                if column not in frame:
                    frame = frame.iloc[0:0]
                    break
                frame = frame[frame[column].isin(_allowed_values(allowed))]
            if frame.empty:
                continue
            frames.append(frame)
            audit["selected_conditions"] += 1
            audit["selected_rows"] += int(len(frame))

    if not frames:
        return pd.DataFrame(), audit
    return pd.concat(frames, ignore_index=True, sort=False), audit


def run_e10(config: dict[str, Any], artifacts: RunArtifacts, *, resume: bool, dry_run: bool) -> None:
    """Estimate response leakage after genuine profile transport/matching."""

    section = config["experiments"]["E10"]
    if dry_run:
        print("[dry-run] E10 consumes completed node records from its source experiments")
        return
    profile_sets = section.get("profile_sets", _E10_DEFAULT_PROFILE_SETS)
    nodes, loading_audit = _load_e10_source_nodes(artifacts, section, profile_sets)
    print(
        "E10 source loader: "
        f"selected {loading_audit['selected_conditions']}/"
        f"{loading_audit['completed_source_conditions']} completed source conditions; "
        f"{loading_audit['selected_rows']} node rows"
    )
    if nodes.empty:
        return
    required_adjustment_columns = {
        "node_id",
        "membership",
        "class_label",
        "block_id",
        *[str(value) for value in section.get("observations", ["logistic_loss"])],
    }
    for covariates in profile_sets.values():
        required_adjustment_columns.update(
            _E10_DERIVED_PROFILE_INPUTS.get(column, column) for column in covariates
        )
    missing_adjustment_columns = sorted(required_adjustment_columns - set(nodes))
    if missing_adjustment_columns:
        raise RuntimeError(
            "E10 selected source panels are missing required adjustment columns: "
            f"{missing_adjustment_columns}"
        )
    nodes["log_degree"] = np.log1p(nodes["degree"].to_numpy(float))
    nodes["log_proxy_degree"] = np.log1p(
        np.maximum(nodes.get("proxy_degree", pd.Series(0.0, index=nodes.index)).to_numpy(float), 0.0)
    )
    nodes["log_proxy_neighbor_feature_dispersion"] = np.log1p(
        np.maximum(
            nodes.get(
                "proxy_neighbor_feature_dispersion", pd.Series(0.0, index=nodes.index)
            ).to_numpy(float),
            0.0,
        )
    )
    thresholds = AdjustmentThresholds(
        propensity_clip=float(section.get("propensity_clip", 0.05)),
        max_abs_smd=float(section.get("max_abs_smd", 0.10)),
        min_ess_fraction=float(section.get("min_ess_fraction", 0.20)),
        min_match_rate=float(section.get("min_match_rate", 0.50)),
        matching_caliper=float(section.get("matching_caliper", 1.50)),
        max_weighted_ks=float(section.get("max_weighted_ks", 0.10)),
        max_normalized_wasserstein=float(
            section.get("max_normalized_wasserstein", 0.10)
        ),
        min_variance_ratio=float(section.get("min_variance_ratio", 0.80)),
        max_variance_ratio=float(section.get("max_variance_ratio", 1.25)),
    )
    condition_columns = [column for column in _E10_CONDITION_COLUMNS if column in nodes]
    planned_conditions = int(
        nodes.groupby(condition_columns, dropna=False, observed=True).ngroups
        * len(profile_sets)
    )
    expected_conditions = section.get("expected_conditions")
    if expected_conditions is not None and planned_conditions != int(expected_conditions):
        raise RuntimeError(
            "E10 source preflight found "
            f"{planned_conditions} planned conditions, but the preregistered config "
            f"expects {int(expected_conditions)}. Check that E7/E11 completed and that "
            "source_filters still match their condition metadata."
        )
    print(f"E10 source preflight: {planned_conditions} profile-adjustment conditions")
    version = int(section.get("profile_adjustment_version", 1))
    for keys, panel in nodes.groupby(condition_columns, dropna=False, observed=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        source_metadata = dict(zip(condition_columns, key_values))
        for profile_set, covariates in profile_sets.items():
            if any(column not in panel for column in covariates):
                continue
            factors = {
                "experiment": "E10",
                "condition_family": "profile_adjustment",
                "profile_adjustment_version": version,
                "source_experiment": source_metadata.get("experiment"),
                "source_graph_id": source_metadata.get("graph_id"),
                "source_split_id": source_metadata.get("split_id"),
                "source_sampler": source_metadata.get("sampler"),
                "source_model_family": source_metadata.get("model_family", "ridge"),
                "profile_set": profile_set,
            }
            condition = condition_id(**factors)
            metadata = {**factors, **{f"source_{key}": value for key, value in source_metadata.items()}}

            def factory(
                panel=panel.copy(),
                covariates=list(covariates),
                profile_set=profile_set,
                metadata=metadata,
                source_metadata=source_metadata,
            ):
                adjusted = adjust_profile_panel(
                    panel,
                    covariates,
                    profile_set=profile_set,
                    thresholds=thresholds,
                    seed=stable_seed(
                        int(config["seed"]),
                        "E10",
                        source_metadata.get("graph_id"),
                        source_metadata.get("split_id"),
                        profile_set,
                    ),
                    observations=section.get("observations", ["logistic_loss"]),
                )
                audit_replicas = {
                    int(value) for value in section.get("record_audit_graph_replicas", [])
                }
                source_replica = source_metadata.get("graph_replica")
                retain_records = bool(
                    section.get("store_all_record_level", False)
                    or (
                        audit_replicas
                        and pd.notna(source_replica)
                        and int(source_replica) in audit_replicas
                    )
                )
                if not retain_records:
                    adjusted["profile_adjustment_records"] = pd.DataFrame()
                    adjusted["matching_pairs"] = pd.DataFrame()
                for table_name, table in adjusted.items():
                    if table is None or table.empty:
                        continue
                    for key, value in metadata.items():
                        table[key] = value
                checks = adjusted["adjusted_attack_metrics"][
                    [
                        "profile_set",
                        "adjustment_method",
                        "observation",
                        "max_abs_smd",
                        "ess_member",
                        "ess_nonmember",
                        "match_or_retained_rate",
                        "max_weighted_ks",
                        "max_normalized_wasserstein",
                        "variance_balance_ok",
                        "distribution_balance_ok",
                        "propensity_crossfit_ok",
                        "balance_ok",
                        "decision",
                    ]
                ].copy()
                checks["check_id"] = "E10_profile_adjustment_balance"
                checks["criterion"] = (
                    "max |SMD| <= configured threshold with adequate ESS/match rate"
                )
                for key, value in metadata.items():
                    checks[key] = value
                adjusted["scientific_checks"] = checks
                return adjusted

            _write_or_skip(
                artifacts, "E10", condition, metadata, factory, resume=resume, dry_run=dry_run
            )


RUNNERS = {
    "E1": run_e1,
    "E2": run_e2,
    "E3": run_e3,
    "E4": run_e4,
    "E5": run_e5,
    "E6": run_e6,
    "E7": run_e7,
    "E8": run_e8,
    "E9": run_e9,
    "E10": run_e10,
    "E11": run_e11,
}


def normalize_experiment_list(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    inverse = {name.lower(): key for key, name in EXPERIMENTS.items()}
    for value in values:
        token = str(value).strip()
        key = token.upper()
        if key not in EXPERIMENTS:
            key = inverse.get(token.lower(), "")
        if key not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment {value!r}; choose from {sorted(EXPERIMENTS)}")
        if key not in result:
            result.append(key)
    return result


def run_suite(
    config: dict[str, Any],
    artifacts: RunArtifacts,
    experiments: Iterable[str],
    *,
    resume: bool = False,
    dry_run: bool = False,
) -> None:
    selected = normalize_experiment_list(experiments)
    # E8/E10 consume prior artifacts, so producers always run first.
    consumers = [key for key in ("E8", "E10") if key in selected]
    selected = [key for key in selected if key not in consumers] + consumers
    for key in selected:
        if not config["experiments"].get(key, {}).get("enabled", True):
            continue
        print(f"[{key}] {EXPERIMENTS[key]}")
        RUNNERS[key](config, artifacts, resume=resume, dry_run=dry_run)
    if not dry_run:
        artifacts.aggregate()
