from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source.route1_csbm.metrics import (
    classifier_attack_metrics,
    distribution_diagnostics,
    heldout_threshold_metrics,
    permutation_calibrated_ks,
)


def _load(
    run_dir: Path,
    table: str,
    columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    path = run_dir / "tables" / f"{table}.csv.gz"
    if not path.exists():
        return pd.DataFrame()
    usecols = None
    if columns is not None:
        requested = set(columns)
        header = pd.read_csv(path, nrows=0).columns
        usecols = [column for column in header if column in requested]
        if not usecols:
            return pd.DataFrame()
    # Route1 tables intentionally concatenate heterogeneous experiment schemas;
    # reading the complete column before inference avoids chunk-level mixed-type
    # warnings without coercing identifiers or categorical metadata.
    return pd.read_csv(path, usecols=usecols, low_memory=False)


_NODE_GROUP_COLUMNS = (
    "experiment",
    "membership_unit",
    "sampler",
    "query_protocol",
    "classifier_variant",
    "model_family",
    "lambda",
    "abs_lambda",
    "avg_degree_target",
    "num_nodes",
    "ridge_eta",
    "aggregation",
    "intervention_version",
    "target_var_Psi_ratio",
    "rewire_strength",
    "dataset",
    "label_mode",
)

_GROUPED_ATTACK_SETS = {
    "loss_only": ["logistic_loss"],
    "struct_oracle": ["H", "V", "Psi", "degree"],
    "struct_practical": [
        "proxy_degree",
        "proxy_V",
        "proxy_feature_cosine",
        "proxy_neighbor_feature_dispersion",
    ],
    "joint_oracle_loss": ["H", "V", "Psi", "degree", "logistic_loss"],
    "joint_practical_loss": [
        "proxy_degree",
        "proxy_V",
        "proxy_feature_cosine",
        "proxy_neighbor_feature_dispersion",
        "proxy_crossfit_prediction_agreement",
        "logistic_loss",
    ],
    "composite_vector": ["logistic_loss", "neighbor_inference_mean"],
}

_GROUPED_ATTACK_FEATURE_COLUMNS = tuple(
    dict.fromkeys(
        feature
        for columns in _GROUPED_ATTACK_SETS.values()
        for feature in columns
    )
)

_E3_NODE_COLUMNS = (
    "experiment",
    "query_protocol",
    "sampler",
    "membership_unit",
    "classifier_variant",
    "lambda",
    "avg_degree_target",
    "num_nodes",
    "graph_id",
    "split_id",
    "membership",
    "Psi",
    "margin",
    "logistic_loss",
    "squared_loss",
    "neighbor_inference_mean",
    "neighbor_composite_sum",
)

_GAUSSIAN_DIAGNOSTIC_COLUMNS = (
    "experiment",
    "query_protocol",
    "sampler",
    "membership_unit",
    "classifier_variant",
    "lambda",
    "avg_degree_target",
    "num_nodes",
    "scope",
    "observation",
    "gmm_bic_delta",
    "variance_ratio_member_to_nonmember",
    "member_normalized_wasserstein_normal",
    "nonmember_normalized_wasserstein_normal",
    "graph_replica",
    "graph_id",
)

_NODE_ANALYSIS_COLUMNS = set(_NODE_GROUP_COLUMNS) | {
    "graph_id",
    "split_id",
    "membership",
    *_GROUPED_ATTACK_FEATURE_COLUMNS,
    *_E3_NODE_COLUMNS,
}

_NODE_CATEGORY_COLUMNS = (
    "experiment",
    "graph_id",
    "split_id",
    "membership_unit",
    "sampler",
    "query_protocol",
    "classifier_variant",
    "model_family",
    "aggregation",
    "dataset",
    "label_mode",
)


def _node_header_and_first_row(path: Path) -> tuple[list[str], dict[str, str]]:
    """Read a condition schema and routing values without materializing its nodes."""

    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
            values = next(reader)
        except StopIteration as exc:
            raise RuntimeError(f"completed node table is empty or malformed: {path}") from exc
    if len(values) != len(header):
        raise RuntimeError(
            f"completed node table has {len(values)} fields but {len(header)} columns: {path}"
        )
    return header, dict(zip(header, values))


def _index_node_conditions(run_dir: Path) -> tuple[pd.DataFrame, set[str]]:
    """Index successful node conditions using only each gzip header/first row."""

    rows: list[dict[str, object]] = []
    available_columns: set[str] = set()
    condition_root = run_dir / "conditions"
    for success_path in sorted(condition_root.glob("*/*/_SUCCESS.json")):
        node_path = success_path.parent / "node_records.csv.gz"
        if not node_path.exists():
            continue
        header, first = _node_header_and_first_row(node_path)
        relevant = set(header) & _NODE_ANALYSIS_COLUMNS
        available_columns.update(relevant)
        experiment = first.get("experiment") or success_path.parent.parent.name
        row: dict[str, object] = {
            "_node_path": str(node_path),
            "_condition_id": success_path.parent.name,
        }
        for column in _NODE_GROUP_COLUMNS:
            value = first.get(column)
            row[column] = value if value not in (None, "") else np.nan
        row["experiment"] = experiment
        rows.append(row)
    if not rows:
        return pd.DataFrame(), available_columns
    return pd.DataFrame(rows), available_columns


def _compact_node_categories(frame: pd.DataFrame) -> pd.DataFrame:
    for column in _NODE_CATEGORY_COLUMNS:
        if column in frame and (
            pd.api.types.is_object_dtype(frame[column])
            or pd.api.types.is_string_dtype(frame[column])
        ):
            frame[column] = frame[column].astype("category")
    return frame


def _load_condition_node_tables(
    paths: Iterable[str | Path],
    columns: Iterable[str],
) -> pd.DataFrame:
    """Load a projected union schema from a bounded collection of conditions."""

    requested = list(dict.fromkeys(columns))
    requested_set = set(requested)
    frames: list[pd.DataFrame] = []
    for value in sorted(str(path) for path in paths):
        path = Path(value)
        frame = pd.read_csv(
            path,
            usecols=lambda column: column in requested_set,
            low_memory=False,
        ).reindex(columns=requested)
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=requested)
    return _compact_node_categories(
        pd.concat(frames, ignore_index=True, sort=False)
    )


def _load_e3_analysis_nodes(
    node_index: pd.DataFrame,
    available_columns: set[str],
) -> pd.DataFrame:
    if node_index.empty or "experiment" not in node_index:
        return pd.DataFrame()
    selected = node_index[node_index["experiment"].astype(str) == "E3"]
    columns = [column for column in _E3_NODE_COLUMNS if column in available_columns]
    nodes = _load_condition_node_tables(selected["_node_path"], columns)
    if not nodes.empty:
        print(
            "Analyzer E3 node loader: "
            f"{len(selected)} condition files, {len(nodes)} rows, "
            f"{nodes.memory_usage(deep=True).sum() / 2**20:.1f} MiB"
        )
    return nodes


def _analysis_settings(config: dict) -> dict:
    analysis = config.get("analysis", {}) if isinstance(config, dict) else {}
    parity = analysis.get("parity", {})
    e6 = config.get("experiments", {}).get("E6", {}) if isinstance(config, dict) else {}
    e11 = config.get("experiments", {}).get("E11", {}) if isinstance(config, dict) else {}
    return {
        "min_independent_graphs": int(analysis.get("min_independent_graphs", 20)),
        "bootstrap_replicates": int(parity.get("bootstrap_replicates", 2000)),
        "sesoi_absolute_effect": float(parity.get("sesoi_absolute_effect", 1e-4)),
        "parity_margin": float(parity.get("parity_margin", 0.10)),
        "ks_permutations": int(analysis.get("ks_permutations", 499)),
        "heldout_repeats": int(analysis.get("heldout_repeats", 50)),
        "e4_remainder_tolerance": float(
            analysis.get("e4_remainder_tolerance", 0.25)
        ),
        "e6_expected_doses": [
            float(value) for value in e6.get("target_var_psi_ratios", [])
        ],
        "e6_min_valid_doses": int(analysis.get("e6_min_valid_doses", 3)),
        "e6_min_var_psi_relative_span": float(
            analysis.get("e6_min_var_psi_relative_span", 0.20)
        ),
        "e6_min_complete_panel_fraction": float(
            analysis.get("e6_min_complete_panel_fraction", 0.80)
        ),
        "e6_mean_psi_signal_sesoi": float(
            analysis.get("e6_mean_psi_signal_sesoi", 0.10)
        ),
        "e11_utility_threshold": 0.5
        + float(e11.get("utility_margin_above_chance", 0.05)),
    }


def protocol_analysis_role(protocol: object) -> str:
    value = str(protocol)
    if value == "full_symmetric":
        return "primary"
    if value == "role_asymmetric":
        return "protocol_negative_control"
    if value == "induced_symmetric":
        return "degenerate_membership_revealing"
    return "unclassified"


def _graph_bootstrap_mean(
    values: np.ndarray, *, seed: int, replicates: int
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, values.size, size=(int(replicates), values.size))
    means = values[draws].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def signed_lambda_gates(
    trials: pd.DataFrame, settings: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = settings or _analysis_settings({})
    e1 = trials[trials.get("experiment", pd.Series(dtype=str)) == "E1"].copy()
    if "abs_lambda" in e1:
        e1 = e1[e1["abs_lambda"] > 0]
    if e1.empty:
        return pd.DataFrame(), pd.DataFrame()
    index = [
        column
        for column in (
            "pair_id",
            "graph_replica",
            "split_replica",
            "abs_lambda",
            "avg_degree_target",
            "num_nodes",
            "membership_unit",
            "classifier_variant",
        )
        if column in e1
    ]
    rows: list[dict] = []
    effects = {
        "neighbor_inference_membership_gap": "fixed_model_query_perturbation",
        "decomposition_mean_graph_exact_neighbor_logistic_loss_mean": "retrained_graph_spillover",
    }
    for column, effect_name in effects.items():
        if column not in e1 or not e1[column].notna().any():
            continue
        pivot = e1.pivot_table(index=index, columns="lambda", values=column, aggfunc="mean")
        for keys, values in pivot.iterrows():
            key_values = keys if isinstance(keys, tuple) else (keys,)
            record = dict(zip(index, key_values))
            magnitude = float(record["abs_lambda"])
            if -magnitude not in values or magnitude not in values:
                continue
            negative = float(values[-magnitude])
            positive = float(values[magnitude])
            even_component = 0.5 * (positive + negative)
            odd_component = 0.5 * (positive - negative)
            denominator = abs(positive) + abs(negative) + 1e-12
            rows.append(
                {
                    **record,
                    "effect": effect_name,
                    "effect_negative_lambda": negative,
                    "effect_positive_lambda": positive,
                    "even_component": even_component,
                    "odd_component": odd_component,
                    "even_error": abs(positive - negative) / denominator,
                    "odd_error": abs(positive + negative) / denominator,
                }
            )
    parity = pd.DataFrame(rows)
    gates: list[dict] = []
    if not parity.empty:
        gate_groups = [
            column
            for column in (
                "effect",
                "membership_unit",
                "classifier_variant",
                "abs_lambda",
                "avg_degree_target",
                "num_nodes",
            )
            if column in parity
        ]
        for group, panel in parity.groupby(gate_groups, dropna=False):
            group_values = group if isinstance(group, tuple) else (group,)
            group_columns = gate_groups
            graph_scores: list[float] = []
            graph_signals: list[float] = []
            for _, graph_panel in panel.groupby("graph_replica", dropna=False):
                even_energy = float(np.square(graph_panel["even_component"]).sum())
                odd_energy = float(np.square(graph_panel["odd_component"]).sum())
                graph_scores.append((odd_energy - even_energy) / (odd_energy + even_energy + 1e-18))
                graph_signals.append(
                    float(
                        np.sqrt(
                            np.mean(
                                np.square(graph_panel["effect_negative_lambda"])
                                + np.square(graph_panel["effect_positive_lambda"])
                            )
                        )
                    )
                )
            score, low, high = _graph_bootstrap_mean(
                np.asarray(graph_scores),
                seed=17291 + len(gates),
                replicates=settings["bootstrap_replicates"],
            )
            signal = float(np.mean(graph_signals))
            effect_name = str(group_values[group_columns.index("effect")]) if "effect" in group_columns else ""
            variant = str(group_values[group_columns.index("classifier_variant")]) if "classifier_variant" in group_columns else ""
            expected = {
                ("fixed_model_query_perturbation", "learned"): "even",
                ("fixed_model_query_perturbation", "fixed_mu"): "odd",
                ("fixed_model_query_perturbation", "positive_alignment_control"): "odd",
                ("retrained_graph_spillover", "learned"): "even",
            }.get((effect_name, variant), "unspecified")
            n_graphs = len(graph_scores)
            margin = settings["parity_margin"]
            if n_graphs < settings["min_independent_graphs"]:
                decision = "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
                reason = "confirmatory parity requires the preregistered number of independent graphs"
            elif signal < settings["sesoi_absolute_effect"]:
                decision = "INCONCLUSIVE_LOW_SIGNAL"
                reason = "RMS effect is below the smallest effect size of interest"
            elif expected == "even" and high < -margin:
                decision, reason = "SUPPORTED_EXPECTED_EVEN", "graph-bootstrap interval supports even parity"
            elif expected == "even" and low > margin:
                decision, reason = "FALSIFIED_EXPECTED_EVEN", "graph-bootstrap interval supports odd parity"
            elif expected == "odd" and low > margin:
                decision, reason = "SUPPORTED_EXPECTED_ODD", "graph-bootstrap interval supports odd parity"
            elif expected == "odd" and high < -margin:
                decision, reason = "FALSIFIED_EXPECTED_ODD", "graph-bootstrap interval supports even parity"
            else:
                decision, reason = "INCONCLUSIVE_PARITY", "interval overlaps the preregistered parity margin"
            gates.append(
                {
                    **dict(zip(group_columns, group_values)),
                    "check_id": "neighbor_signed_lambda_parity",
                    "hypothesis_id": "H-parity",
                    "estimand": "graph-level normalized odd-energy minus even-energy",
                    "analysis_scope": "E1 paired signed lambda; graph replica is the independent unit",
                    "expected_parity": expected,
                    "estimate": score,
                    "ci_low": low,
                    "ci_high": high,
                    "signal_rms": signal,
                    "tolerance": margin,
                    "criterion": "positive supports odd; negative supports even; CI must clear parity margin",
                    "decision": decision,
                    "reason": reason,
                    "n_graphs": int(n_graphs),
                    "n_pairs": int(len(panel)),
                }
            )
    return parity, pd.DataFrame(gates)


def exploratory_mean_cancellation(trials: pd.DataFrame) -> pd.DataFrame:
    """Report data-selected cancellation candidates without confirmatory labels."""

    e1 = trials[(trials.get("experiment", pd.Series(dtype=str)) == "E1")]
    if e1.empty or "composite_membership_mean_gap" not in e1:
        return pd.DataFrame()
    learned = e1[e1.get("classifier_variant", "learned") == "learned"]
    if learned.empty:
        return pd.DataFrame()
    candidate = learned.loc[learned["composite_membership_mean_gap"].abs().idxmin()]
    return pd.DataFrame(
        [
            {
                "analysis_role": "exploratory_data_selected_candidate",
                "reason_not_confirmatory": "condition selected and evaluated on the same data",
                "graph_replica": candidate.get("graph_replica", np.nan),
                "lambda": candidate.get("lambda", np.nan),
                "mean_gap": candidate["composite_membership_mean_gap"],
                "empirical_ks_raw": candidate.get("attack_neighbor_composite_ks_advantage", np.nan),
                "empirical_auc": candidate.get("attack_neighbor_composite_auc", np.nan),
                "decision": "EXPLORATORY_ONLY",
            }
        ]
    )


def grouped_shadow_attacks(nodes: pd.DataFrame, repeats: int = 3) -> pd.DataFrame:
    """Train attacks with whole graph replicas held out.

    This is the primary synthetic learned-attack estimate. Per-trial attacks in
    ``trial_metrics`` use graph blocks and are conditional single-graph audits.
    """

    if nodes.empty or "graph_id" not in nodes:
        return pd.DataFrame()
    condition_columns = [
        column
        for column in _NODE_GROUP_COLUMNS
        if column in nodes
    ]
    rows = []
    for keys, panel in nodes.groupby(condition_columns, dropna=False, observed=True):
        if panel["graph_id"].nunique() < 4:
            continue
        key_values = keys if isinstance(keys, tuple) else (keys,)
        metadata = dict(zip(condition_columns, key_values))
        metadata["analysis_role"] = protocol_analysis_role(metadata.get("query_protocol", ""))
        labels = panel["membership"].to_numpy(int)
        groups = panel["graph_id"].astype(str).to_numpy()
        for name, columns in _GROUPED_ATTACK_SETS.items():
            if any(column not in panel for column in columns):
                continue
            features = panel[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
            try:
                result = classifier_attack_metrics(
                    features,
                    labels,
                    groups,
                    seed=7817,
                    repeats=repeats,
                    allow_sample_fallback=False,
                )
            except ValueError:
                continue
            rows.append({**metadata, "attack_set": name, "evaluation_unit": "held_out_graph_id", **result})
    return pd.DataFrame(rows)


def _stream_grouped_shadow_attacks(
    node_index: pd.DataFrame,
    available_columns: set[str],
    *,
    repeats: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate held-graph attacks one factor cell at a time."""

    if node_index.empty:
        return pd.DataFrame(), pd.DataFrame()
    group_columns = [
        column for column in _NODE_GROUP_COLUMNS if column in available_columns
    ]
    panel_columns = [
        column
        for column in (
            *group_columns,
            "graph_id",
            "membership",
            *_GROUPED_ATTACK_FEATURE_COLUMNS,
        )
        if column in available_columns
    ]
    if "graph_id" not in panel_columns or "membership" not in panel_columns:
        raise RuntimeError(
            "grouped shadow attacks require graph_id and membership in node records"
        )
    grouped: list[tuple[object, pd.DataFrame]]
    if group_columns:
        grouper: object = group_columns[0] if len(group_columns) == 1 else group_columns
        grouped = list(
            node_index.groupby(
                grouper,
                dropna=False,
                observed=True,
                sort=True,
            )
        )
    else:
        grouped = [((), node_index)]

    result_frames: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []
    total_cells = len(grouped)
    for cell_index, (_, descriptors) in enumerate(grouped, start=1):
        panel = _load_condition_node_tables(
            descriptors["_node_path"], panel_columns
        )
        experiment = (
            str(panel["experiment"].iloc[0])
            if "experiment" in panel and not panel.empty
            else "unknown"
        )
        if cell_index == 1 or cell_index % 5 == 0 or cell_index == total_cells:
            print(
                "Analyzer grouped attacks: "
                f"cell {cell_index}/{total_cells}, {experiment}, "
                f"{len(descriptors)} files, {len(panel)} rows"
            )
        attacks = grouped_shadow_attacks(panel, repeats=repeats)
        if not attacks.empty:
            result_frames.append(attacks)
        audit_rows.append(
            {
                "cell_index": cell_index,
                "experiment": experiment,
                "condition_files": int(len(descriptors)),
                "node_rows": int(len(panel)),
                "graph_ids": int(panel["graph_id"].nunique()),
                "attack_rows": int(len(attacks)),
                "panel_memory_mib": float(panel.memory_usage(deep=True).sum() / 2**20),
            }
        )
        del panel

    if result_frames:
        results = pd.concat(result_frames, ignore_index=True, sort=False)
        sort_columns = [
            column
            for column in (*_NODE_GROUP_COLUMNS, "attack_set")
            if column in results
        ]
        results = results.sort_values(
            sort_columns,
            kind="stable",
            na_position="last",
        ).reset_index(drop=True)
    else:
        results = pd.DataFrame()
    return results, pd.DataFrame(audit_rows)


def pooled_score_diagnostics(nodes: pd.DataFrame) -> pd.DataFrame:
    if nodes.empty:
        return pd.DataFrame()
    e3 = nodes[nodes["experiment"] == "E3"]
    if e3.empty:
        return pd.DataFrame()
    rows = []
    groups = [column for column in ("membership_unit", "lambda", "avg_degree_target") if column in e3]
    for keys, panel in e3.groupby(groups, dropna=False, observed=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        metadata = dict(zip(groups, key_values))
        for observation in ("margin", "logistic_loss", "squared_loss", "neighbor_inference_mean", "neighbor_composite_sum"):
            for record in distribution_diagnostics(
                panel[observation].to_numpy(float), panel["membership"].to_numpy(int), panel["Psi"].to_numpy(float)
            ):
                rows.append({"experiment": "E3", **metadata, "observation": observation, **record})
    return pd.DataFrame(rows)


def aggregate_summary(trials: pd.DataFrame) -> pd.DataFrame:
    if trials.empty:
        return trials
    metric_columns = [
        column
        for column in trials.columns
        if column.startswith("attack_") and column.endswith(("_auc", "_ks_advantage"))
    ]
    metric_columns += [
        column
        for column in (
            "classifier_alignment",
            "neighbor_inference_membership_gap",
            "member_logistic_risk",
            "nonmember_logistic_risk",
            "var_Psi",
            "gaussian_empirical_advantage_error",
        )
        if column in trials
    ]
    group_columns = [
        column
        for column in (
            "experiment",
            "membership_unit",
            "sampler",
            "query_protocol",
            "classifier_variant",
            "model_family",
            "lambda",
            "avg_degree_target",
            "num_nodes",
            "ridge_eta",
            "target_var_Psi_ratio",
            "rewire_strength",
            "dataset",
            "label_mode",
        )
        if column in trials
    ]
    if not metric_columns:
        return pd.DataFrame()
    summary = trials.groupby(group_columns, dropna=False, observed=True)[metric_columns].agg(["mean", "std", "count"])
    summary.columns = [f"{left}_{right}" for left, right in summary.columns]
    result = summary.reset_index()
    if "query_protocol" in result:
        result["analysis_role"] = result["query_protocol"].map(protocol_analysis_role)
    else:
        result["analysis_role"] = "unclassified"
    return result


def e4_remainder_gates(
    decomposition: pd.DataFrame, settings: dict | None = None
) -> pd.DataFrame:
    settings = settings or _analysis_settings({})
    if decomposition.empty:
        return pd.DataFrame()
    panel = decomposition.copy()
    if "query_protocol" in panel:
        panel = panel[panel["query_protocol"] == "full_symmetric"]
    rows: list[dict] = []
    observations = ("squared_loss", "logistic_loss", "neighbor_logistic_loss_mean", "composite_sum")
    for observation in observations:
        required = [
            f"direct_exact_{observation}",
            f"graph_exact_{observation}",
            f"direct_if_{observation}",
            f"graph_if_{observation}",
        ]
        if any(column not in panel for column in required):
            continue
        direct_error = (panel[required[0]] - panel[required[2]]).abs()
        graph_error = (panel[required[1]] - panel[required[3]]).abs()
        training_denominator = panel[required[0]].abs() + panel[required[1]].abs()
        training_ratio = (direct_error + graph_error) / training_denominator.where(
            training_denominator > 1e-12
        )
        full_denominator_column = f"all_channel_l1_{observation}"
        remainder_column = f"influence_remainder_{observation}"
        if full_denominator_column in panel and remainder_column in panel:
            full_denominator = panel[full_denominator_column].abs()
            full_ratio = panel[remainder_column].abs() / full_denominator.where(
                full_denominator > 1e-12
            )
        else:
            # Backward-compatible reconstruction for older E4 tables.
            query_column = f"query_exact_{observation}"
            full_denominator = training_denominator + (
                panel[query_column].abs() if query_column in panel else 0.0
            )
            total_column = f"total_exact_{observation}"
            full_remainder = (
                panel[total_column]
                - panel[required[2]]
                - panel[required[3]]
                - (panel[query_column] if query_column in panel else 0.0)
            )
            full_ratio = full_remainder.abs() / full_denominator.where(
                full_denominator > 1e-12
            )

        estimands = {
            "training_channel_approximation": {
                "ratio": training_ratio,
                "check_id": f"E4_first_order_training_channel_{observation}",
                "estimand": "(|direct-direct_IF|+|graph-graph_IF|)/(|direct|+|graph|)",
                "role": "component_diagnostic",
            },
            "full_channel_remainder": {
                "ratio": full_ratio,
                "check_id": f"E4_full_channel_remainder_{observation}",
                "estimand": "|total-direct_IF-graph_IF-query|/(|direct|+|graph|+|query|)",
                "role": "primary_cancellation_safe_remainder",
            },
        }
        for estimand_name, specification in estimands.items():
            ratio = specification["ratio"]
            working = panel.assign(_ratio=ratio).dropna(subset=["_ratio"])
            if working.empty:
                continue
            graph_columns = [
                column
                for column in (
                    "graph_replica",
                    "num_nodes",
                    "avg_degree_target",
                    "ridge_eta",
                    "membership_unit",
                    "aggregation",
                )
                if column in working
            ]
            graph_summary = (
                working.groupby(graph_columns, dropna=False)["_ratio"]
                .agg(graph_ratio="median", n_targets="size")
                .reset_index()
            )
            cell_columns = [
                column for column in graph_columns if column != "graph_replica"
            ]
            groups = (
                graph_summary.groupby(cell_columns, dropna=False)
                if cell_columns
                else [((), graph_summary)]
            )
            for cell, cell_panel in groups:
                values = cell_panel["graph_ratio"].to_numpy(float)
                estimate, low, high = _graph_bootstrap_mean(
                    values,
                    seed=21881 + len(rows),
                    replicates=settings["bootstrap_replicates"],
                )
                n_graphs = (
                    cell_panel["graph_replica"].nunique()
                    if "graph_replica" in cell_panel
                    else len(cell_panel)
                )
                tolerance = settings["e4_remainder_tolerance"]
                if n_graphs < settings["min_independent_graphs"]:
                    decision = "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
                    reason = "target nodes were collapsed before counting independent graph replicas"
                elif high <= tolerance:
                    decision = "EMPIRICAL_SMALL_REMAINDER"
                    reason = "graph-bootstrap interval is below the preregistered tolerance"
                elif low > tolerance:
                    decision = "EMPIRICAL_LARGE_REMAINDER"
                    reason = "graph-bootstrap interval exceeds the preregistered tolerance"
                else:
                    decision = "INCONCLUSIVE_REMAINDER"
                    reason = "interval crosses the preregistered tolerance"
                cell_values = cell if isinstance(cell, tuple) else (cell,)
                raw_cell = panel
                for column, value in zip(cell_columns, cell_values):
                    raw_cell = raw_cell[
                        raw_cell[column].isna()
                        if pd.isna(value)
                        else raw_cell[column] == value
                    ]
                raw_ratio = ratio.loc[raw_cell.index]
                rows.append(
                    {
                        **dict(zip(cell_columns, cell_values)),
                        "check_id": specification["check_id"],
                        "hypothesis_id": "H-E4-first-order",
                        "estimand": specification["estimand"],
                        "estimand_name": estimand_name,
                        "estimand_role": specification["role"],
                        "analysis_scope": "E4 full_symmetric; targets collapsed within graph",
                        "observation": observation,
                        "estimate": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "tolerance": tolerance,
                        "criterion": f"upper graph-bootstrap limit <= {tolerance:g}",
                        "decision": decision,
                        "reason": reason,
                        "n_graphs": int(n_graphs),
                        "n_targets": int(len(raw_cell)),
                        "n_targets_defined": int(cell_panel["n_targets"].sum()),
                        "undefined_denominator_fraction": float(raw_ratio.isna().mean()),
                    }
                )
    return pd.DataFrame(rows)


def gaussian_gates(
    trials: pd.DataFrame,
    diagnostics: pd.DataFrame,
    nodes: pd.DataFrame,
    settings: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit E3 shape separately from held-graph operational calibration."""

    settings = settings or _analysis_settings({})
    rows: list[dict] = []
    extra: list[dict] = []
    e3_diag = diagnostics[diagnostics.get("experiment", pd.Series(dtype=str)) == "E3"].copy()
    required_scope = {"query_protocol", "sampler", "membership_unit"}
    if not e3_diag.empty and not required_scope.issubset(e3_diag.columns):
        rows.append(
            {
                "check_id": "E3_scope_verification",
                "hypothesis_id": "H-G-scope",
                "analysis_scope": "E3 uniform full_symmetric, separated by membership semantics",
                "decision": "INCONCLUSIVE_SCOPE_UNVERIFIABLE",
                "reason": f"diagnostic table is missing {sorted(required_scope - set(e3_diag.columns))}",
                "n_graphs": 0,
            }
        )
        e3_diag = e3_diag.iloc[0:0]
    else:
        e3_diag = e3_diag[
            (e3_diag["query_protocol"] == "full_symmetric")
            & (e3_diag["sampler"] == "uniform")
        ]

    cell_candidates = (
        "membership_unit",
        "classifier_variant",
        "lambda",
        "avg_degree_target",
        "num_nodes",
    )
    diag_cells = [column for column in cell_candidates if column in e3_diag]
    overall = e3_diag[e3_diag.get("scope", pd.Series(dtype=str)) == "overall"]
    for cell, cell_panel in overall.groupby(diag_cells, dropna=False, observed=True):
        cell_values = cell if isinstance(cell, tuple) else (cell,)
        metadata = dict(zip(diag_cells, cell_values))
        for observation in ("margin", "logistic_loss"):
            panel = cell_panel[cell_panel["observation"] == observation].copy()
            if panel.empty:
                continue
            panel["_shape_support"] = np.where(
                panel["gmm_bic_delta"].notna(),
                (panel["gmm_bic_delta"] <= 10).astype(float),
                np.nan,
            )
            panel["_variance_support"] = np.where(
                panel["variance_ratio_member_to_nonmember"].notna(),
                panel["variance_ratio_member_to_nonmember"].between(0.8, 1.25).astype(float),
                np.nan,
            )
            panel["_wasserstein"] = panel[
                [
                    "member_normalized_wasserstein_normal",
                    "nonmember_normalized_wasserstein_normal",
                ]
            ].median(axis=1, skipna=True)
            graph_key = "graph_replica" if "graph_replica" in panel else "graph_id"
            graph_summary = panel.groupby(graph_key, dropna=False).agg(
                shape_support=("_shape_support", "mean"),
                variance_support=("_variance_support", "mean"),
                wasserstein=("_wasserstein", "median"),
            )
            n_graphs = int(len(graph_summary))
            shape, shape_low, shape_high = _graph_bootstrap_mean(
                graph_summary["shape_support"].to_numpy(float),
                seed=28111 + len(rows),
                replicates=settings["bootstrap_replicates"],
            )
            wasserstein, w_low, w_high = _graph_bootstrap_mean(
                graph_summary["wasserstein"].to_numpy(float),
                seed=28211 + len(rows),
                replicates=settings["bootstrap_replicates"],
            )
            variance, variance_low, variance_high = _graph_bootstrap_mean(
                graph_summary["variance_support"].to_numpy(float),
                seed=28311 + len(rows),
                replicates=settings["bootstrap_replicates"],
            )
            if n_graphs < settings["min_independent_graphs"]:
                shape_decision = variance_decision = "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
            elif shape_low >= 0.8 and w_high <= 0.10:
                shape_decision = "SUPPORTED_APPROXIMATE_SHAPE"
                variance_decision = (
                    "SUPPORTED_COMMON_VARIANCE" if variance_low >= 0.8 else
                    "FALSIFIED_COMMON_VARIANCE" if variance_high < 0.8 else
                    "INCONCLUSIVE_COMMON_VARIANCE"
                )
            else:
                shape_decision = (
                    "FALSIFIED_SINGLE_GAUSSIAN_SHAPE"
                    if shape_high < 0.8 or w_low > 0.10
                    else "INCONCLUSIVE_GAUSSIAN_SHAPE"
                )
                variance_decision = (
                    "SUPPORTED_COMMON_VARIANCE" if variance_low >= 0.8 else
                    "FALSIFIED_COMMON_VARIANCE" if variance_high < 0.8 else
                    "INCONCLUSIVE_COMMON_VARIANCE"
                )
            available = float(
                panel[["gmm_bic_delta", "_wasserstein"]].notna().all(axis=1).mean()
            )
            common = {
                **metadata,
                "analysis_scope": "E3 uniform full_symmetric; masks collapsed inside graph",
                "observation": observation,
                "n_graphs": n_graphs,
                "n_trials": int(len(panel)),
                "available_fraction": available,
            }
            rows.extend(
                [
                    {
                        **common,
                        "check_id": f"E3_{observation}_gaussian_shape",
                        "hypothesis_id": "H-G-shape",
                        "estimand": "graph-level shape-support rate and normalized W1",
                        "estimate": shape,
                        "ci_low": shape_low,
                        "ci_high": shape_high,
                        "normalized_wasserstein_median": wasserstein,
                        "wasserstein_ci_low": w_low,
                        "wasserstein_ci_high": w_high,
                        "tolerance": 0.8,
                        "criterion": "shape-support lower CI >= 0.8 and normalized-W1 upper CI <= 0.10",
                        "decision": shape_decision,
                        "reason": "single-Gaussian shape is separate from common variance and attack calibration",
                    },
                    {
                        **common,
                        "check_id": f"E3_{observation}_common_variance",
                        "hypothesis_id": "H-G-equal-variance",
                        "estimand": "graph-level rate with member/nonmember variance ratio in [0.8,1.25]",
                        "estimate": variance,
                        "ci_low": variance_low,
                        "ci_high": variance_high,
                        "tolerance": 0.8,
                        "criterion": "support-rate lower CI >= 0.8",
                        "decision": variance_decision,
                        "reason": "unequal variance is allowed by Assumption G and invalidates the common-variance formula only",
                    },
                ]
            )

    e3_trials = trials[trials.get("experiment", pd.Series(dtype=str)) == "E3"].copy()
    if not e3_trials.empty:
        if required_scope.issubset(e3_trials.columns):
            e3_trials = e3_trials[
                (e3_trials["query_protocol"] == "full_symmetric")
                & (e3_trials["sampler"] == "uniform")
            ]
        else:
            e3_trials = e3_trials.iloc[0:0]
    trial_cells = [column for column in cell_candidates if column in e3_trials]
    if "gaussian_empirical_auc_error" in e3_trials:
        for cell, panel in e3_trials.groupby(trial_cells, dropna=False, observed=True):
            cell_values = cell if isinstance(cell, tuple) else (cell,)
            metadata = dict(zip(trial_cells, cell_values))
            graph_key = "graph_replica" if "graph_replica" in panel else "graph_id"
            graph_error = panel.groupby(graph_key)["gaussian_empirical_auc_error"].apply(
                lambda values: float(np.mean(np.abs(values)))
            )
            estimate, low, high = _graph_bootstrap_mean(
                graph_error.to_numpy(float),
                seed=29411 + len(rows),
                replicates=settings["bootstrap_replicates"],
            )
            n_graphs = int(graph_error.size)
            decision = (
                "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
                if n_graphs < settings["min_independent_graphs"]
                else "SUPPORTED_OPERATIONAL_APPROXIMATION"
                if high <= 0.02
                else "FALSIFIED_OPERATIONAL_APPROXIMATION"
                if low > 0.02
                else "INCONCLUSIVE_OPERATIONAL_CALIBRATION"
            )
            rows.append(
                {
                    **metadata,
                    "check_id": "E3_gaussian_operational_auc_calibration",
                    "hypothesis_id": "H-G-operational",
                    "estimand": "graph-level mean absolute Gaussian AUC calibration error",
                    "analysis_scope": "E3 uniform full_symmetric; masks collapsed inside graph",
                    "observation": "logistic_loss",
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "tolerance": 0.02,
                    "criterion": "upper graph-bootstrap limit <= 0.02",
                    "decision": decision,
                    "reason": "AUC has no in-sample threshold supremum bias",
                    "n_graphs": n_graphs,
                    "n_trials": int(len(panel)),
                }
            )

    e3_nodes = nodes[nodes.get("experiment", pd.Series(dtype=str)) == "E3"].copy()
    if not e3_nodes.empty:
        if required_scope.issubset(e3_nodes.columns):
            e3_nodes = e3_nodes[
                (e3_nodes["query_protocol"] == "full_symmetric")
                & (e3_nodes["sampler"] == "uniform")
            ]
        else:
            e3_nodes = e3_nodes.iloc[0:0]
    node_cells = [column for column in cell_candidates if column in e3_nodes]
    for cell, panel in e3_nodes.groupby(node_cells, dropna=False, observed=True):
        if panel["graph_id"].nunique() < 4:
            continue
        cell_values = cell if isinstance(cell, tuple) else (cell,)
        metadata = dict(zip(node_cells, cell_values))
        strata = panel["graph_id"].astype(str) + "|" + panel["split_id"].astype(str)
        calibrated = permutation_calibrated_ks(
            panel["membership"],
            panel["logistic_loss"],
            lower_is_member=True,
            strata=strata,
            n_permutations=settings["ks_permutations"],
            seed=31991 + len(extra),
        )
        heldout = heldout_threshold_metrics(
            panel["membership"],
            panel["logistic_loss"],
            panel["graph_id"],
            lower_is_member=True,
            repeats=settings["heldout_repeats"],
            seed=32003 + len(extra),
        )
        extra.append(
            {"check_id": "E3_loss_ks_null_calibration", **metadata, **calibrated, **heldout}
        )
    return pd.DataFrame(rows), pd.DataFrame(extra)


def heterogeneity_slopes(
    trials: pd.DataFrame, settings: dict | None = None, seed: int = 991
) -> tuple[pd.DataFrame, pd.DataFrame]:
    settings = settings or _analysis_settings({})
    e6 = trials[trials.get("experiment", pd.Series(dtype=str)) == "E6"].copy()
    if e6.empty:
        return pd.DataFrame(), pd.DataFrame()
    e6["privacy_auc_above_null"] = e6.get("attack_logistic_loss_auc", np.nan) - 0.5
    e6["_intervention_valid"] = True
    if "intervention_valid_for_causal_comparison" in e6:
        validity = e6["intervention_valid_for_causal_comparison"]
        if validity.dtype != bool:
            validity = validity.astype(str).str.lower().eq("true")
        e6["_intervention_valid"] = validity
    rows = []
    outcomes = {
        "scalar_formula_risk_slope_per_var_Psi": "scalar_formula_squared_risk",
        "scalar_empirical_formula_risk_slope_per_var_Psi": "scalar_empirical_formula_squared_risk",
        "scalar_empirical_ols_risk_slope_per_var_Psi": "scalar_empirical_ols_squared_risk",
        "learned_squared_risk_slope_per_var_Psi": "nonmember_squared_risk",
        "logistic_risk_slope_per_var_Psi": "nonmember_logistic_risk",
        "privacy_auc_slope_per_var_Psi": "privacy_auc_above_null",
    }
    for (lambda_value, graph_replica), panel in e6.groupby(["lambda", "graph_replica"], dropna=False):
        valid_panel = panel[panel["_intervention_valid"]].copy()
        valid_doses = (
            valid_panel["target_var_Psi_ratio"].nunique()
            if "target_var_Psi_ratio" in valid_panel
            else len(valid_panel)
        )
        mean_var = float(valid_panel["var_Psi"].mean()) if not valid_panel.empty else np.nan
        relative_span = (
            float((valid_panel["var_Psi"].max() - valid_panel["var_Psi"].min()) / max(abs(mean_var), 1e-12))
            if valid_panel["var_Psi"].nunique() >= 2
            else 0.0
        )
        expected = settings["e6_expected_doses"]
        expected_present = True
        if expected and "target_var_Psi_ratio" in valid_panel:
            observed = set(np.round(valid_panel["target_var_Psi_ratio"].to_numpy(float), 10))
            expected_present = set(np.round(np.asarray(expected, dtype=float), 10)).issubset(observed)
        eligible = bool(
            valid_doses >= settings["e6_min_valid_doses"]
            and relative_span >= settings["e6_min_var_psi_relative_span"]
            and expected_present
        )
        if "target_var_Psi_ratio" in valid_panel and not valid_panel.empty:
            baseline_index = (valid_panel["target_var_Psi_ratio"] - 1.0).abs().idxmin()
            baseline_abs_mean_psi = abs(float(valid_panel.loc[baseline_index, "mean_Psi"]))
        else:
            baseline_abs_mean_psi = abs(float(valid_panel["mean_Psi"].mean())) if not valid_panel.empty else np.nan
        record = {
            "lambda": lambda_value,
            "graph_replica": graph_replica,
            "n_variants": int(len(panel)),
            "n_valid_doses": int(valid_doses),
            "var_Psi_relative_span": relative_span,
            "all_expected_doses_present": bool(expected_present),
            "complete_valid_panel": eligible,
            "baseline_abs_mean_Psi": baseline_abs_mean_psi,
        }
        for metric, outcome in outcomes.items():
            if outcome not in valid_panel:
                record[metric] = np.nan
                continue
            usable = valid_panel.dropna(subset=["var_Psi", outcome])
            record[metric] = (
                float(np.polyfit(usable["var_Psi"], usable[outcome], 1)[0])
                if eligible and usable["var_Psi"].nunique() >= 2
                else np.nan
            )
        rows.append(record)
    slopes = pd.DataFrame(rows)
    gates = []
    rng = np.random.default_rng(seed)
    if not slopes.empty:
        for lambda_value, panel in slopes.groupby("lambda"):
            feasibility = panel["complete_valid_panel"].astype(float).to_numpy()
            feasibility_estimate, feasibility_low, feasibility_high = _graph_bootstrap_mean(
                feasibility,
                seed=seed + 10000 + len(gates),
                replicates=settings["bootstrap_replicates"],
            )
            feasibility_threshold = settings["e6_min_complete_panel_fraction"]
            feasibility_decision = (
                "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
                if len(panel) < settings["min_independent_graphs"]
                else "SUPPORTED_INTERVENTION_FEASIBILITY"
                if feasibility_low >= feasibility_threshold
                else "FALSIFIED_INTERVENTION_FEASIBILITY"
                if feasibility_high < feasibility_threshold
                else "INCONCLUSIVE_INTERVENTION_FEASIBILITY"
            )
            gates.append(
                {
                    "check_id": "E6_complete_valid_dose_panel",
                    "hypothesis_id": "H-E6-design-feasibility",
                    "estimand": "fraction of graph replicas with a complete nuisance-valid dose panel",
                    "analysis_scope": "E6 graph replica is the independent unit",
                    "lambda": lambda_value,
                    "estimate": feasibility_estimate,
                    "ci_low": feasibility_low,
                    "ci_high": feasibility_high,
                    "criterion": f"lower graph-bootstrap limit >= {feasibility_threshold:g}",
                    "decision": feasibility_decision,
                    "reason": "intervention feasibility is gated separately from the scientific effect direction",
                    "n_graphs": int(len(panel)),
                }
            )
            for metric in outcomes:
                values = panel.loc[panel["complete_valid_panel"], metric].dropna().to_numpy(float)
                if values.size == 0:
                    continue
                draws = rng.integers(
                    0,
                    values.size,
                    size=(settings["bootstrap_replicates"], values.size),
                )
                means = values[draws].mean(axis=1)
                low, high = np.quantile(means, [0.025, 0.975])
                low_mean_signal = bool(
                    panel.loc[panel["complete_valid_panel"], "baseline_abs_mean_Psi"].mean()
                    < settings["e6_mean_psi_signal_sesoi"]
                )
                if values.size < settings["min_independent_graphs"]:
                    decision = "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
                    criterion = "at least the preregistered number of independent graph replicas is required"
                elif metric.startswith("scalar_formula"):
                    decision = (
                        "INCONCLUSIVE_LOW_MEAN_PSI"
                        if low_mean_signal
                        else "SUPPORTED_POPULATION_ALGEBRA"
                        if low > 0
                        else "FALSIFIED_CONTROLLED_SENSITIVITY"
                        if high < 0
                        else "INCONCLUSIVE_CONTROLLED_SENSITIVITY"
                    )
                    criterion = "strict positivity is predicted only when baseline |mean Psi| exceeds the preregistered SESOI"
                elif metric.startswith("scalar_empirical"):
                    decision = (
                        "INCONCLUSIVE_LOW_MEAN_PSI"
                        if low_mean_signal
                        else "EMPIRICAL_SCALAR_BRIDGE_POSITIVE"
                        if low > 0
                        else "EMPIRICAL_SCALAR_BRIDGE_NEGATIVE"
                        if high < 0
                        else "INCONCLUSIVE_EMPIRICAL_SCALAR_BRIDGE"
                    )
                    criterion = "finite scalar CSBM risk is the direct empirical bridge to the population formula"
                elif metric.startswith("learned_squared"):
                    decision = "INCONCLUSIVE_LOW_MEAN_PSI" if low_mean_signal else "EMPIRICAL_LEARNED_BRIDGE_POSITIVE" if low > 0 else "EMPIRICAL_LEARNED_BRIDGE_NEGATIVE" if high < 0 else "INCONCLUSIVE_EMPIRICAL_LEARNED_BRIDGE"
                    criterion = "finite learned-ridge squared risk is a separate graph-correlated bridge"
                elif metric.startswith("logistic"):
                    decision = "DESCRIPTIVE_POSITIVE" if low > 0 else "DESCRIPTIVE_NEGATIVE" if high < 0 else "DESCRIPTIVE_INCONCLUSIVE"
                    criterion = "logistic risk is a secondary descriptive outcome"
                else:
                    decision = "H_SUPPORTED_POSITIVE" if low > 0 else "H_FALSIFIED_NEGATIVE" if high < 0 else "H_INCONCLUSIVE"
                    criterion = "Hypothesis H uses graph-level AUC above a permuted-membership null"
                gates.append(
                    {
                        "check_id": f"E6_{metric}",
                        "hypothesis_id": "H-population-risk-algebra" if metric.startswith("scalar_formula") else "H-population-risk-bridge" if metric.startswith(("scalar_empirical", "learned_squared")) else "H-heterogeneity-MIA" if metric.startswith("privacy") else "descriptive",
                        "estimand": outcomes[metric],
                        "analysis_scope": "E6 nuisance-valid complete graph panels",
                        "lambda": lambda_value,
                        "estimate": float(values.mean()),
                        "ci_low": float(low),
                        "ci_high": float(high),
                        "criterion": criterion,
                        "decision": decision,
                        "reason": "squared risk, logistic risk and privacy are not interchangeable estimands",
                        "n_graphs": int(values.size),
                    }
                )
    return slopes, pd.DataFrame(gates)


def profile_adjustment_gates(
    adjusted: pd.DataFrame,
    settings: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gate E10 design validity and residual leakage on independent graphs."""

    settings = settings or _analysis_settings({})
    if adjusted.empty:
        return pd.DataFrame(), pd.DataFrame()
    panel = adjusted[adjusted.get("adjustment_method", "raw") != "raw"].copy()
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame()
    if panel["balance_ok"].dtype != bool:
        panel["balance_ok"] = panel["balance_ok"].astype(str).str.lower().eq("true")
    graph_key = (
        "source_graph_replica"
        if "source_graph_replica" in panel
        else "source_graph_id"
    )
    cell_columns = [
        column
        for column in (
            "source_experiment",
            "source_sampler",
            "source_model_family",
            "source_membership_unit",
            "source_lambda",
            "source_avg_degree_target",
            "profile_set",
            "adjustment_method",
            "target_population",
            "observation",
        )
        if column in panel
    ]
    summaries: list[dict] = []
    gates: list[dict] = []
    for cell, cell_panel in panel.groupby(cell_columns, dropna=False, observed=True):
        cell_values = cell if isinstance(cell, tuple) else (cell,)
        metadata = dict(zip(cell_columns, cell_values))
        graph = cell_panel.groupby(graph_key, dropna=False).agg(
            balance_ok=("balance_ok", "all"),
            auc=("auc", "mean"),
            ks_advantage=("ks_advantage", "mean"),
            max_abs_smd=("max_abs_smd", "max"),
            max_weighted_ks=("max_weighted_ks", "max"),
            max_normalized_wasserstein=("max_normalized_wasserstein", "max"),
            ess_member=("ess_member", "min"),
            ess_nonmember=("ess_nonmember", "min"),
            match_or_retained_rate=("match_or_retained_rate", "min"),
        )
        n_graphs = int(len(graph))
        valid_fraction, valid_low, valid_high = _graph_bootstrap_mean(
            graph["balance_ok"].astype(float).to_numpy(),
            seed=40111 + len(gates),
            replicates=settings["bootstrap_replicates"],
        )
        threshold = settings["e6_min_complete_panel_fraction"]
        validity_decision = (
            "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
            if n_graphs < settings["min_independent_graphs"]
            else "SUPPORTED_PROFILE_BALANCE"
            if valid_low >= threshold
            else "FALSIFIED_PROFILE_BALANCE"
            if valid_high < threshold
            else "INCONCLUSIVE_PROFILE_BALANCE"
        )
        gates.append(
            {
                **metadata,
                "check_id": "E10_distributional_profile_balance",
                "hypothesis_id": "H-profile-adjustment-design",
                "estimand": "fraction of graph panels passing mean, variance, KS, W1 and positivity gates",
                "analysis_scope": "E10; graph replica is independent unit",
                "estimate": valid_fraction,
                "ci_low": valid_low,
                "ci_high": valid_high,
                "criterion": f"lower graph-bootstrap limit >= {threshold:g}",
                "decision": validity_decision,
                "reason": "mean SMD alone is insufficient for the distributional route",
                "n_graphs": n_graphs,
            }
        )
        valid_graph = graph[graph["balance_ok"]]
        auc_effect = valid_graph["auc"].to_numpy(float) - 0.5
        auc, auc_low, auc_high = _graph_bootstrap_mean(
            auc_effect,
            seed=40211 + len(gates),
            replicates=settings["bootstrap_replicates"],
        )
        residual_decision = (
            "INCONCLUSIVE_INSUFFICIENT_VALID_GRAPHS"
            if len(valid_graph) < settings["min_independent_graphs"]
            else "SUPPORTED_RESIDUAL_RESPONSE_LEAKAGE"
            if auc_low > 0
            else "NO_RESIDUAL_RESPONSE_LEAKAGE_EVIDENCE"
            if auc_high <= 0.02
            else "INCONCLUSIVE_RESIDUAL_RESPONSE_LEAKAGE"
        )
        gates.append(
            {
                **metadata,
                "check_id": "E10_adjusted_response_auc",
                "hypothesis_id": "H-profile-adjusted-response-leakage",
                "estimand": "adjusted loss AUC minus 0.5 in the method-specific target population",
                "analysis_scope": "E10 nuisance-valid panels only; target populations are not conflated",
                "estimate": auc,
                "ci_low": auc_low,
                "ci_high": auc_high,
                "criterion": "lower CI > 0 supports residual response leakage; upper CI <= 0.02 is negligible",
                "decision": residual_decision,
                "reason": "raw, overlap and matched samples target different populations, so raw-adjusted deltas are descriptive only",
                "n_graphs": int(len(valid_graph)),
            }
        )
        summaries.append(
            {
                **metadata,
                "n_graphs": n_graphs,
                "n_valid_graphs": int(len(valid_graph)),
                "balance_valid_fraction": valid_fraction,
                "adjusted_auc_mean": float(valid_graph["auc"].mean()) if len(valid_graph) else np.nan,
                "adjusted_ks_mean": float(valid_graph["ks_advantage"].mean()) if len(valid_graph) else np.nan,
                "max_abs_smd_median": float(graph["max_abs_smd"].median()),
                "max_weighted_ks_median": float(graph["max_weighted_ks"].median()),
                "max_normalized_wasserstein_median": float(graph["max_normalized_wasserstein"].median()),
            }
        )
    return pd.DataFrame(summaries), pd.DataFrame(gates)


def architecture_transfer_gates(
    trials: pd.DataFrame,
    settings: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit paired E11 utility, structural invariance and response leakage."""

    settings = settings or _analysis_settings({})
    panel = trials[trials.get("experiment", pd.Series(dtype=str)) == "E11"].copy()
    if panel.empty:
        return pd.DataFrame(), pd.DataFrame()
    determinism_columns = {
        "determinism_policy",
        "deterministic_algorithms_enabled",
        "deterministic_algorithms_warn_only",
        "cublas_workspace_config",
        "device",
    }
    determinism_auditable = determinism_columns.issubset(panel.columns)
    if determinism_auditable:
        enabled = panel["deterministic_algorithms_enabled"]
        warn_only = panel["deterministic_algorithms_warn_only"]
        if enabled.dtype != bool:
            enabled = enabled.astype(str).str.lower().eq("true")
        if warn_only.dtype != bool:
            warn_only = warn_only.astype(str).str.lower().eq("true")
        cuda = panel["device"].astype(str).str.startswith("cuda")
        workspace_ok = panel["cublas_workspace_config"].isin([":4096:8", ":16:8"])
        panel["_determinism_valid"] = (
            panel["determinism_policy"].astype(str).eq("strict")
            & enabled
            & ~warn_only
            & (~cuda | workspace_ok)
        )
    else:
        panel["_determinism_valid"] = False
    cell_columns = [
        column
        for column in (
            "membership_unit",
            "sampler",
            "lambda",
            "avg_degree_target",
            "num_nodes",
            "model_family",
        )
        if column in panel
    ]
    summaries: list[dict] = []
    gates: list[dict] = []
    for cell, cell_panel in panel.groupby(cell_columns, dropna=False, observed=True):
        cell_values = cell if isinstance(cell, tuple) else (cell,)
        metadata = dict(zip(cell_columns, cell_values))
        graph = cell_panel.groupby("graph_replica", dropna=False).agg(
            auc=("attack_logistic_loss_auc", "mean"),
            nonmember_accuracy=("nonmember_accuracy", "mean"),
            determinism_valid=("_determinism_valid", "all"),
        )
        auc, auc_low, auc_high = _graph_bootstrap_mean(
            graph["auc"].to_numpy(float) - 0.5,
            seed=50111 + len(gates),
            replicates=settings["bootstrap_replicates"],
        )
        n_graphs = int(len(graph))
        leakage_decision = (
            "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
            if n_graphs < settings["min_independent_graphs"]
            else "SUPPORTED_ARCHITECTURE_RESPONSE_LEAKAGE"
            if auc_low > 0
            else "NO_ARCHITECTURE_RESPONSE_LEAKAGE_EVIDENCE"
            if auc_high <= 0.02
            else "INCONCLUSIVE_ARCHITECTURE_RESPONSE_LEAKAGE"
        )
        utility_threshold = settings["e11_utility_threshold"]
        utility_rate = float((graph["nonmember_accuracy"] >= utility_threshold).mean())
        utility_decision = (
            "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
            if n_graphs < settings["min_independent_graphs"]
            else "SUPPORTED_NONDEGENERATE_UTILITY"
            if utility_rate >= 0.8
            else "FALSIFIED_NONDEGENERATE_UTILITY"
        )
        determinism_rate = float(graph["determinism_valid"].mean())
        determinism_decision = (
            "INCONCLUSIVE_RUNTIME_UNVERIFIABLE"
            if not determinism_auditable
            else "INCONCLUSIVE_INSUFFICIENT_GRAPHS"
            if n_graphs < settings["min_independent_graphs"]
            else "SUPPORTED_STRICT_DETERMINISM"
            if determinism_rate == 1.0
            else "INCONCLUSIVE_NONDETERMINISTIC_RUNTIME"
        )
        summaries.append(
            {
                **metadata,
                "n_graphs": n_graphs,
                "loss_auc_mean": float(graph["auc"].mean()),
                "loss_auc_above_null_ci_low": auc_low,
                "loss_auc_above_null_ci_high": auc_high,
                "nonmember_accuracy_mean": float(graph["nonmember_accuracy"].mean()),
                "utility_valid_rate": utility_rate,
                "strict_determinism_rate": determinism_rate,
            }
        )
        gates.extend(
            [
                {
                    **metadata,
                    "check_id": "E11_loss_auc_above_null",
                    "hypothesis_id": "H-architecture-transfer",
                    "estimand": "graph-level loss AUC minus 0.5",
                    "analysis_scope": "E11 full_symmetric; graph replica is independent unit",
                    "estimate": auc,
                    "ci_low": auc_low,
                    "ci_high": auc_high,
                    "criterion": "lower CI > 0 supports response leakage",
                    "decision": leakage_decision,
                    "reason": "each architecture is gated separately before cross-architecture interpretation",
                    "n_graphs": n_graphs,
                },
                {
                    **metadata,
                    "check_id": "E11_determinism_runtime",
                    "hypothesis_id": "H-E11-runtime-validity",
                    "estimand": "fraction of graph replicas using strict audited deterministic runtime",
                    "analysis_scope": "E11 paired architecture transfer",
                    "estimate": determinism_rate,
                    "criterion": "= 1 with auditable runtime metadata",
                    "decision": determinism_decision,
                    "reason": "confirmatory architecture comparisons require the same strict runtime policy",
                    "n_graphs": n_graphs,
                },
                {
                    **metadata,
                    "check_id": "E11_utility_validity",
                    "hypothesis_id": "H-architecture-utility",
                    "estimand": f"fraction of graphs with nonmember accuracy >= {utility_threshold:g}",
                    "analysis_scope": "E11 binary CSBM",
                    "estimate": utility_rate,
                    "criterion": ">= 0.8",
                    "decision": utility_decision,
                    "reason": "privacy comparisons are uninterpretable for degenerate models",
                    "n_graphs": n_graphs,
                },
            ]
        )

    invariant_columns = [
        column
        for column in ("var_Psi", "member_mean_Psi", "nonmember_mean_Psi", "attack_propensity_auc")
        if column in panel
    ]
    pair_columns = [
        column
        for column in (
            "graph_replica",
            "split_replica",
            "membership_unit",
            "sampler",
            "lambda",
            "avg_degree_target",
            "num_nodes",
        )
        if column in panel
    ]
    for column in invariant_columns:
        ranges = panel.groupby(pair_columns, dropna=False)[column].agg(
            lambda values: float(np.nanmax(values) - np.nanmin(values))
        )
        maximum = float(ranges.max()) if len(ranges) else np.nan
        gates.append(
            {
                "check_id": f"E11_structural_invariance_{column}",
                "hypothesis_id": "H-E11-paired-design",
                "estimand": "maximum within-pair range across model families",
                "analysis_scope": "E11 graph, mask and structural profile are paired across architectures",
                "estimate": maximum,
                "tolerance": 1e-12,
                "criterion": "<= 1e-12",
                "decision": "SUPPORTED_PAIRED_INVARIANCE" if maximum <= 1e-12 else "FALSIFIED_PAIRED_INVARIANCE",
                "reason": "architectures must not change the graph or membership design",
                "n_graphs": int(panel["graph_replica"].nunique()),
            }
        )
    return pd.DataFrame(summaries), pd.DataFrame(gates)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate Route-1 results and emit falsification gates.")
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    output = run_dir / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    trials = _load(run_dir, "trial_metrics")
    decomposition = _load(run_dir, "decomposition")
    diagnostics = _load(
        run_dir,
        "diagnostics",
        columns=_GAUSSIAN_DIAGNOSTIC_COLUMNS,
    )
    adjusted_attacks = _load(run_dir, "adjusted_attack_metrics")
    profile_balance = _load(run_dir, "profile_balance")
    node_index, available_node_columns = _index_node_conditions(run_dir)
    print(
        "Analyzer node index: "
        f"{len(node_index)} completed condition files; "
        f"{len(available_node_columns)} relevant schema columns"
    )
    e3_nodes = _load_e3_analysis_nodes(node_index, available_node_columns)
    e3_node_rows = int(len(e3_nodes))
    config_path = run_dir / "resolved_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    settings = _analysis_settings(config)
    summary = aggregate_summary(trials)
    parity, signed_gates = signed_lambda_gates(trials, settings)
    cancellation = exploratory_mean_cancellation(trials)
    heterogeneity, heterogeneity_gates = heterogeneity_slopes(trials, settings)
    print("Analyzer Gaussian gates and null calibration")
    gaussian_scientific_gates, gaussian_diagnostics = gaussian_gates(
        trials, diagnostics, e3_nodes, settings
    )
    print("Analyzer pooled E3 score diagnostics")
    pooled_diagnostics = pooled_score_diagnostics(e3_nodes)
    del e3_nodes
    remainder_gates = e4_remainder_gates(decomposition, settings)
    profile_summary, profile_gates = profile_adjustment_gates(
        adjusted_attacks, settings
    )
    architecture_summary, architecture_gates = architecture_transfer_gates(
        trials, settings
    )
    gates = pd.concat(
        [
            signed_gates,
            remainder_gates,
            gaussian_scientific_gates,
            heterogeneity_gates,
            profile_gates,
            architecture_gates,
        ],
        ignore_index=True,
        sort=False,
    )
    print("Analyzer graph-held-out attacks by bounded condition cell")
    all_grouped_attacks, node_analysis_audit = _stream_grouped_shadow_attacks(
        node_index,
        available_node_columns,
    )
    grouped_attacks = all_grouped_attacks[
        all_grouped_attacks.get("analysis_role", pd.Series(dtype=str)) == "primary"
    ].copy()
    protocol_attacks = all_grouped_attacks[
        all_grouped_attacks.get("analysis_role", pd.Series(dtype=str)) != "primary"
    ].copy()
    summary.to_csv(output / "aggregate_summary.csv", index=False)
    parity.to_csv(output / "signed_lambda_parity.csv", index=False)
    cancellation.to_csv(output / "exploratory_mean_cancellation.csv", index=False)
    gates.to_csv(output / "scientific_gates.csv", index=False)
    grouped_attacks.to_csv(output / "grouped_shadow_attacks.csv", index=False)
    protocol_attacks.to_csv(output / "protocol_artifact_attacks.csv", index=False)
    gaussian_diagnostics.to_csv(output / "gaussian_null_calibration.csv", index=False)
    pooled_diagnostics.to_csv(output / "pooled_score_diagnostics.csv", index=False)
    heterogeneity.to_csv(output / "heterogeneity_graph_slopes.csv", index=False)
    profile_summary.to_csv(output / "profile_adjustment_summary.csv", index=False)
    profile_balance.to_csv(output / "profile_balance_audit.csv", index=False)
    architecture_summary.to_csv(output / "architecture_transfer_summary.csv", index=False)
    node_analysis_audit.to_csv(output / "node_analysis_cell_audit.csv", index=False)
    with (output / "analysis_manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "gate_schema_version": 3,
                "summary_rows": len(summary),
                "parity_rows": len(parity),
                "exploratory_cancellation_rows": len(cancellation),
                "gate_rows": len(gates),
                "grouped_attack_rows": len(grouped_attacks),
                "protocol_artifact_attack_rows": len(protocol_attacks),
                "gaussian_null_calibration_rows": len(gaussian_diagnostics),
                "pooled_diagnostic_rows": len(pooled_diagnostics),
                "heterogeneity_slope_rows": len(heterogeneity),
                "profile_adjustment_summary_rows": len(profile_summary),
                "profile_balance_rows": len(profile_balance),
                "architecture_transfer_summary_rows": len(architecture_summary),
                "node_loader_mode": "completed_condition_cell_streaming",
                "source_node_condition_files": len(node_index),
                "source_node_rows_streamed": (
                    int(node_analysis_audit["node_rows"].sum())
                    if not node_analysis_audit.empty
                    else 0
                ),
                "e3_projected_node_rows": e3_node_rows,
                "grouped_attack_cells": len(node_analysis_audit),
                "max_grouped_attack_cell_rows": (
                    int(node_analysis_audit["node_rows"].max())
                    if not node_analysis_audit.empty
                    else 0
                ),
                "max_grouped_attack_cell_memory_mib": (
                    float(node_analysis_audit["panel_memory_mib"].max())
                    if not node_analysis_audit.empty
                    else 0.0
                ),
            },
            handle,
            indent=2,
        )
    print(output)


if __name__ == "__main__":
    main()
