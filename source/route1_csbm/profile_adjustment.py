from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import weighted_scalar_attack_metrics


FORBIDDEN_ADJUSTMENT_COLUMNS = {
    "logistic_loss",
    "squared_loss",
    "margin",
    "confidence",
    "correct",
    "leverage",
    "neighbor_inference_mean",
    "neighbor_inference_sum",
    "proxy_target_prediction_agreement",
}


@dataclass(frozen=True)
class AdjustmentThresholds:
    propensity_clip: float = 0.05
    max_abs_smd: float = 0.10
    min_ess_fraction: float = 0.20
    min_match_rate: float = 0.50
    matching_caliper: float = 1.50
    max_weighted_ks: float = 0.10
    max_normalized_wasserstein: float = 0.10
    min_variance_ratio: float = 0.80
    max_variance_ratio: float = 1.25


def _validate_covariates(frame: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    selected = list(columns)
    forbidden = sorted(set(selected) & FORBIDDEN_ADJUSTMENT_COLUMNS)
    if forbidden:
        raise ValueError(f"post-treatment columns are forbidden for profile adjustment: {forbidden}")
    missing = [column for column in selected if column not in frame]
    if missing:
        raise ValueError(f"profile adjustment columns are missing: {missing}")
    if not selected:
        raise ValueError("at least one pre-treatment covariate is required")
    return selected


def effective_sample_size(weights: np.ndarray) -> float:
    values = np.asarray(weights, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    denominator = float(np.square(values).sum())
    return float(values.sum() ** 2 / denominator) if denominator > 0 else 0.0


def overlap_weights(membership: np.ndarray, propensity: np.ndarray) -> np.ndarray:
    labels = np.asarray(membership, dtype=int)
    scores = np.asarray(propensity, dtype=float)
    if labels.shape != scores.shape:
        raise ValueError("membership and propensity must have equal shape")
    if not np.all(np.isfinite(scores)) or np.any((scores <= 0) | (scores >= 1)):
        raise ValueError("overlap weights require finite propensities strictly inside (0,1)")
    return np.where(labels == 1, 1.0 - scores, scores)


def cross_fitted_profile_propensity(
    frame: pd.DataFrame,
    covariates: Iterable[str],
    *,
    groups: str = "block_id",
    seed: int = 0,
    folds: int = 5,
) -> np.ndarray:
    columns = _validate_covariates(frame, covariates)
    if groups not in frame:
        raise ValueError(f"group column {groups!r} is required for cross-fitting")
    X = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    labels = frame["membership"].to_numpy(int)
    group_values = frame[groups].to_numpy()
    n_groups = np.unique(group_values).size
    n_splits = min(int(folds), int(n_groups))
    if n_splits < 2:
        raise ValueError("at least two independent blocks are required for propensity cross-fitting")
    for candidate_splits in range(n_splits, 1, -1):
        for attempt in range(16):
            predictions = np.full(labels.size, np.nan, dtype=float)
            splitter = StratifiedGroupKFold(
                n_splits=candidate_splits,
                shuffle=True,
                random_state=seed + 1009 * attempt,
            )
            splits = list(splitter.split(X, labels, group_values))
            if any(np.unique(labels[train]).size != 2 for train, _ in splits):
                continue
            for fold, (train, test) in enumerate(splits):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed + fold,
                    ),
                )
                model.fit(X[train], labels[train])
                predictions[test] = model.predict_proba(X[test])[:, 1]
            if np.all(np.isfinite(predictions)):
                return predictions
    raise ValueError(
        "no grouped cross-fitting partition has both membership classes in every training fold"
    )


def optimal_pair_matching(
    frame: pd.DataFrame,
    covariates: Iterable[str],
    *,
    exact_column: str = "class_label",
    caliper: float = 1.5,
) -> pd.DataFrame:
    """Deterministic one-to-one matching without replacement within label strata."""

    columns = _validate_covariates(frame, covariates)
    if exact_column not in frame:
        raise ValueError(f"exact-match column {exact_column!r} is missing")
    X = frame[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=0)
    scale[scale < 1e-12] = 1.0
    X = (X - mean) / scale
    labels = frame["membership"].to_numpy(int)
    exact = frame[exact_column].to_numpy()
    rows: list[dict[str, Any]] = []
    pair_id = 0
    for stratum in np.unique(exact):
        members = np.flatnonzero((exact == stratum) & (labels == 1))
        nonmembers = np.flatnonzero((exact == stratum) & (labels == 0))
        if members.size == 0 or nonmembers.size == 0:
            continue
        cost = cdist(X[members], X[nonmembers], metric="euclidean")
        # Dummy unmatched columns make the primary objective maximum-cardinality
        # matching inside the caliper; distance is minimized only secondarily.
        unmatched_penalty = float(caliper) + 1.0
        augmented = np.full(
            (members.size, nonmembers.size + members.size),
            unmatched_penalty,
            dtype=float,
        )
        augmented[:, : nonmembers.size] = np.where(
            cost <= float(caliper), cost, 2.0 * unmatched_penalty
        )
        member_position, assigned = linear_sum_assignment(augmented)
        for left, right in zip(member_position, assigned):
            if right >= nonmembers.size:
                continue
            distance = float(cost[left, right])
            if distance > float(caliper):
                continue
            rows.append(
                {
                    "pair_id": pair_id,
                    "member_index": int(members[left]),
                    "nonmember_index": int(nonmembers[right]),
                    "distance": distance,
                    "exact_stratum": str(stratum),
                }
            )
            pair_id += 1
    return pd.DataFrame(rows)


def _weighted_smd(values: np.ndarray, labels: np.ndarray, weights: np.ndarray) -> float:
    means = []
    variances = []
    for label in (1, 0):
        group = labels == label
        w = weights[group]
        x = values[group]
        if w.sum() <= 0:
            return float("nan")
        w = w / w.sum()
        mean = float(np.sum(w * x))
        variance = float(np.sum(w * np.square(x - mean)))
        means.append(mean)
        variances.append(variance)
    pooled = np.sqrt(max(0.5 * (variances[0] + variances[1]), 1e-12))
    return float((means[0] - means[1]) / pooled)


def _weighted_distribution_balance(
    values: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> tuple[float, float, float]:
    groups: list[np.ndarray] = []
    group_weights: list[np.ndarray] = []
    variances: list[float] = []
    for label in (1, 0):
        selected = labels == label
        x = values[selected]
        w = weights[selected].astype(float, copy=True)
        if w.sum() <= 0:
            return float("nan"), float("nan"), float("nan")
        w /= w.sum()
        groups.append(x)
        group_weights.append(w)
        mean = float(np.sum(w * x))
        variances.append(float(np.sum(w * np.square(x - mean))))
    pooled_sd = float(np.sqrt(max(0.5 * sum(variances), 1e-12)))
    wasserstein = float(
        stats.wasserstein_distance(
            groups[0], groups[1], group_weights[0], group_weights[1]
        )
        / pooled_sd
    )
    support = np.unique(np.concatenate(groups))
    member_order = np.argsort(groups[0])
    nonmember_order = np.argsort(groups[1])
    member_values, member_weights = groups[0][member_order], group_weights[0][member_order]
    nonmember_values, nonmember_weights = groups[1][nonmember_order], group_weights[1][nonmember_order]
    member_cdf = np.r_[0.0, np.cumsum(member_weights)][
        np.searchsorted(member_values, support, side="right")
    ]
    nonmember_cdf = np.r_[0.0, np.cumsum(nonmember_weights)][
        np.searchsorted(nonmember_values, support, side="right")
    ]
    weighted_ks = float(np.max(np.abs(member_cdf - nonmember_cdf)))
    variance_ratio = (
        variances[0] / variances[1]
        if variances[1] > 1e-12
        else 1.0
        if variances[0] <= 1e-12
        else float("inf")
    )
    return weighted_ks, wasserstein, float(variance_ratio)


def _balance_rows(
    frame: pd.DataFrame,
    covariates: list[str],
    weights: np.ndarray,
    *,
    method: str,
    profile_set: str,
) -> pd.DataFrame:
    labels = frame["membership"].to_numpy(int)
    rows = []
    for column in covariates:
        values = frame[column].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        weighted_ks, normalized_wasserstein, variance_ratio = _weighted_distribution_balance(
            values, labels, weights
        )
        rows.append(
            {
                "profile_set": profile_set,
                "adjustment_method": method,
                "covariate": column,
                "standardized_mean_difference": _weighted_smd(values, labels, weights),
                "weighted_ks": weighted_ks,
                "normalized_wasserstein": normalized_wasserstein,
                "variance_ratio_member_to_nonmember": variance_ratio,
            }
        )
    return pd.DataFrame(rows)


def adjust_profile_panel(
    frame: pd.DataFrame,
    covariates: Iterable[str],
    *,
    profile_set: str,
    thresholds: AdjustmentThresholds,
    seed: int,
    observations: Iterable[str] = ("logistic_loss",),
) -> dict[str, pd.DataFrame]:
    """Compute raw, overlap-weighted and optimally matched response leakage."""

    columns = _validate_covariates(frame, covariates)
    work = frame.reset_index(drop=True).copy()
    labels = work["membership"].to_numpy(int)
    n_member = int(np.count_nonzero(labels == 1))
    n_nonmember = int(np.count_nonzero(labels == 0))
    try:
        estimated = cross_fitted_profile_propensity(work, columns, seed=seed)
        propensity_crossfit_ok = True
        propensity_crossfit_reason = ""
    except ValueError as exc:
        estimated = np.full(len(work), np.nan, dtype=float)
        propensity_crossfit_ok = False
        propensity_crossfit_reason = str(exc)

    methods: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "raw": (np.ones(len(work), dtype=float), np.full(len(work), -1, dtype=int), estimated),
    }
    if propensity_crossfit_ok:
        clipped = np.clip(
            estimated, thresholds.propensity_clip, 1.0 - thresholds.propensity_clip
        )
        methods["estimated_overlap"] = (
            overlap_weights(labels, clipped),
            np.full(len(work), -1, dtype=int),
            estimated,
        )
    if "propensity" in work and np.all(np.isfinite(work["propensity"])):
        design = np.clip(
            work["propensity"].to_numpy(float),
            thresholds.propensity_clip,
            1.0 - thresholds.propensity_clip,
        )
        methods["design_overlap"] = (
            overlap_weights(labels, design),
            np.full(len(work), -1, dtype=int),
            design,
        )

    matches = optimal_pair_matching(
        work,
        columns,
        caliper=thresholds.matching_caliper,
    )
    matching_weights = np.zeros(len(work), dtype=float)
    matching_pairs = np.full(len(work), -1, dtype=int)
    if not matches.empty:
        for row in matches.itertuples(index=False):
            matching_weights[row.member_index] = 1.0
            matching_weights[row.nonmember_index] = 1.0
            matching_pairs[row.member_index] = int(row.pair_id)
            matching_pairs[row.nonmember_index] = int(row.pair_id)
    methods["optimal_pair_matching"] = (matching_weights, matching_pairs, estimated)

    balance_frames: list[pd.DataFrame] = []
    attack_rows: list[dict[str, Any]] = []
    record_frames: list[pd.DataFrame] = []
    for method, (weights, pair_ids, propensity_used) in methods.items():
        balance = _balance_rows(
            work, columns, weights, method=method, profile_set=profile_set
        )
        max_abs_smd = float(balance["standardized_mean_difference"].abs().max())
        max_weighted_ks = float(balance["weighted_ks"].max())
        max_normalized_wasserstein = float(balance["normalized_wasserstein"].max())
        variance_balance_ok = bool(
            balance["variance_ratio_member_to_nonmember"].between(
                thresholds.min_variance_ratio, thresholds.max_variance_ratio
            ).all()
        )
        ess_member = effective_sample_size(weights[labels == 1])
        ess_nonmember = effective_sample_size(weights[labels == 0])
        retained = weights > 0
        match_rate = (
            float(2 * len(matches) / max(n_member + n_nonmember, 1))
            if method == "optimal_pair_matching"
            else float(retained.mean())
        )
        positivity_ok = bool(
            ess_member >= thresholds.min_ess_fraction * n_member
            and ess_nonmember >= thresholds.min_ess_fraction * n_nonmember
            and (
                method != "optimal_pair_matching"
                or match_rate >= thresholds.min_match_rate
            )
        )
        distribution_balance_ok = bool(
            max_weighted_ks <= thresholds.max_weighted_ks
            and max_normalized_wasserstein <= thresholds.max_normalized_wasserstein
            and variance_balance_ok
        )
        balance_ok = bool(
            max_abs_smd <= thresholds.max_abs_smd
            and distribution_balance_ok
            and positivity_ok
        )
        balance["max_abs_smd"] = max_abs_smd
        balance["ess_member"] = ess_member
        balance["ess_nonmember"] = ess_nonmember
        balance["match_or_retained_rate"] = match_rate
        balance["positivity_ok"] = positivity_ok
        balance["balance_ok"] = balance_ok
        balance["max_weighted_ks"] = max_weighted_ks
        balance["max_normalized_wasserstein"] = max_normalized_wasserstein
        balance["variance_balance_ok"] = variance_balance_ok
        balance["distribution_balance_ok"] = distribution_balance_ok
        balance["propensity_crossfit_ok"] = propensity_crossfit_ok
        balance["propensity_crossfit_reason"] = propensity_crossfit_reason
        balance_frames.append(balance)

        for observation in observations:
            if observation not in work:
                continue
            try:
                metrics = weighted_scalar_attack_metrics(
                    labels,
                    work[observation].to_numpy(float),
                    weights,
                    lower_is_member=observation.endswith("loss"),
                )
            except ValueError:
                metrics = {
                    "auc": np.nan,
                    "ks_advantage": np.nan,
                    "ks_two_sided": np.nan,
                    "tpr_at_1pct_fpr": np.nan,
                    "tpr_at_5pct_fpr": np.nan,
                }
            attack_rows.append(
                {
                    "profile_set": profile_set,
                    "adjustment_method": method,
                    "observation": observation,
                    **metrics,
                    "max_abs_smd": max_abs_smd,
                    "ess_member": ess_member,
                    "ess_nonmember": ess_nonmember,
                    "match_or_retained_rate": match_rate,
                    "balance_ok": balance_ok,
                    "max_weighted_ks": max_weighted_ks,
                    "max_normalized_wasserstein": max_normalized_wasserstein,
                    "variance_balance_ok": variance_balance_ok,
                    "distribution_balance_ok": distribution_balance_ok,
                    "propensity_crossfit_ok": propensity_crossfit_ok,
                    "propensity_crossfit_reason": propensity_crossfit_reason,
                    "target_population": (
                        "original_sample"
                        if method == "raw"
                        else "overlap_population"
                        if method.endswith("overlap")
                        else "matched_common_support_subset"
                    ),
                    "decision": (
                        "BASELINE_RAW"
                        if method == "raw"
                        else "ADJUSTED_ESTIMAND_VALID"
                        if balance_ok
                        else "INCONCLUSIVE_POSITIVITY_OR_BALANCE"
                    ),
                }
            )

        record_frames.append(
            pd.DataFrame(
                {
                    "node_id": work["node_id"].to_numpy(int),
                    "profile_set": profile_set,
                    "adjustment_method": method,
                    "adjustment_weight": weights,
                    "matched_pair_id": pair_ids,
                    "retained": retained,
                    "estimated_propensity": estimated,
                    "propensity_used": propensity_used,
                }
            )
        )

    return {
        "profile_balance": pd.concat(balance_frames, ignore_index=True),
        "adjusted_attack_metrics": pd.DataFrame(attack_rows),
        "profile_adjustment_records": pd.concat(record_frames, ignore_index=True),
        "matching_pairs": matches.assign(profile_set=profile_set),
    }
