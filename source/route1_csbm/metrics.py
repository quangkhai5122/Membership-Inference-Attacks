"""Metrics and distribution checks for the Route-1 CSBM experiments.

The functions in this module deliberately keep the attack observation separate
from the membership label.  In particular, ``lower_is_member`` is explicit for
scalar attacks so that a loss (small means member) is not silently treated like
a confidence score (large means member).

All reported attack metrics are empirical, balanced-prior quantities.  They do
not incorporate a population membership prior.
"""

from __future__ import annotations

from typing import Any
import os
import warnings

import numpy as np
from scipy import stats

# Some Windows/virtualized environments report zero physical cores to loky,
# which otherwise emits a noisy traceback-like warning during GMM diagnostics.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from sklearn import metrics as sk_metrics
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


_TPR_LEVELS = (0.01, 0.05)


def _binary_membership(membership: Any) -> np.ndarray:
    """Return membership as a one-dimensional int array and validate labels."""

    raw = np.asarray(membership)
    if raw.ndim != 1:
        raw = raw.reshape(-1)
    try:
        numeric = raw.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("membership must contain only binary labels 0 and 1") from exc
    if not np.all(np.isfinite(numeric)):
        raise ValueError("membership contains NaN or infinite labels")
    if not np.all(np.isin(numeric, (0.0, 1.0))):
        raise ValueError("membership must contain only binary labels 0 and 1")
    return numeric.astype(np.int8, copy=False)


def _finite_scalar_data(membership: Any, values: Any) -> tuple[np.ndarray, np.ndarray, int]:
    labels = _binary_membership(membership)
    observations = np.asarray(values, dtype=float).reshape(-1)
    if labels.size != observations.size:
        raise ValueError("membership and values must have the same length")
    keep = np.isfinite(observations)
    labels = labels[keep]
    observations = observations[keep]
    if labels.size == 0:
        raise ValueError("no finite observations remain")
    if np.unique(labels).size != 2:
        raise ValueError("both member and non-member observations are required")
    return labels, observations, int((~keep).sum())


def _histogram_tv(member_values: np.ndarray, nonmember_values: np.ndarray) -> tuple[float, int]:
    """Estimate TV after discretising both samples with shared FD-width bins."""

    pooled = np.concatenate((member_values, nonmember_values))
    lo = float(np.min(pooled))
    hi = float(np.max(pooled))
    if lo == hi:
        return 0.0, 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        edges = np.histogram_bin_edges(pooled, bins="fd")
    fd_bins = max(1, int(edges.size - 1))
    # Very fine histograms converge to the unhelpful TV of two empirical atomic
    # measures.  This cap keeps the diagnostic stable at realistic sample sizes.
    max_bins = min(100, max(2, int(np.ceil(np.sqrt(pooled.size)))))
    n_bins = int(np.clip(fd_bins, 2, max_bins))
    edges = np.linspace(lo, hi, n_bins + 1)
    member_hist = np.histogram(member_values, bins=edges)[0].astype(float)
    nonmember_hist = np.histogram(nonmember_values, bins=edges)[0].astype(float)
    member_hist /= member_hist.sum()
    nonmember_hist /= nonmember_hist.sum()
    return float(0.5 * np.abs(member_hist - nonmember_hist).sum()), n_bins


def _tpr_at_fpr(fpr: np.ndarray, tpr: np.ndarray, level: float) -> float:
    eligible = tpr[fpr <= level + np.finfo(float).eps * 8]
    return float(np.max(eligible)) if eligible.size else 0.0


def scalar_attack_metrics(
    membership: Any,
    value: Any,
    lower_is_member: bool = True,
) -> dict[str, float | int | bool]:
    """Evaluate the optimal empirical threshold family for a scalar signal.

    Parameters
    ----------
    membership:
        Binary labels, with one denoting a member.
    value:
        Scalar attack observation such as loss, confidence, or a composite
        score.  Non-finite observations are dropped jointly with their labels.
    lower_is_member:
        Set to ``True`` for losses and ``False`` for scores whose large values
        indicate membership.

    Returns
    -------
    dict
        AUC, one-sided empirical KS advantage ``max(TPR-FPR)``, TPR at 1% and
        5% FPR, and shared-bin histogram TV.  The fixed direction is retained:
        an incorrectly oriented score can therefore have AUC below 0.5 and KS
        advantage zero, which is useful for falsifying a sign prediction.
    """

    labels, values, n_dropped = _finite_scalar_data(membership, value)
    scores = -values if lower_is_member else values
    fpr, tpr, thresholds = sk_metrics.roc_curve(labels, scores, drop_intermediate=False)
    differences = tpr - fpr
    best = int(np.argmax(differences))
    member_values = values[labels == 1]
    nonmember_values = values[labels == 0]
    histogram_tv, histogram_bins = _histogram_tv(member_values, nonmember_values)

    result: dict[str, float | int | bool] = {
        "n": int(labels.size),
        "n_member": int(member_values.size),
        "n_nonmember": int(nonmember_values.size),
        "n_dropped_nonfinite": n_dropped,
        "lower_is_member": bool(lower_is_member),
        "auc": float(sk_metrics.roc_auc_score(labels, scores)),
        "ks_advantage": float(max(0.0, differences[best])),
        "ks_two_sided": float(stats.ks_2samp(member_values, nonmember_values, method="asymp").statistic),
        "ks_threshold_score": float(thresholds[best]),
        "tpr_at_1pct_fpr": _tpr_at_fpr(fpr, tpr, _TPR_LEVELS[0]),
        "tpr_at_5pct_fpr": _tpr_at_fpr(fpr, tpr, _TPR_LEVELS[1]),
        "empirical_tv": histogram_tv,
        "histogram_bins": histogram_bins,
    }
    return result


def permutation_calibrated_ks(
    membership: Any,
    value: Any,
    *,
    lower_is_member: bool = True,
    strata: Any = None,
    n_permutations: int = 499,
    seed: int = 0,
) -> dict[str, float | int | bool]:
    """Calibrate the in-sample one-sided KS supremum against its finite-sample null.

    The empirical threshold is selected and evaluated on the same observations,
    so its null expectation is positive.  This helper preserves the membership
    count within each optional stratum and reports both the raw statistic and a
    permutation-centred diagnostic.  It is intended for scientific gates, not
    as a replacement for a graph-held-out attack estimate.
    """

    if int(n_permutations) != n_permutations or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer")
    raw_labels = _binary_membership(membership)
    observations = np.asarray(value, dtype=float).reshape(-1)
    if raw_labels.size != observations.size:
        raise ValueError("membership and values must have the same length")
    keep = np.isfinite(observations)
    labels = raw_labels[keep]
    observations = observations[keep]
    if labels.size == 0 or np.unique(labels).size != 2:
        raise ValueError("both member and non-member finite observations are required")

    if strata is None:
        stratum_values = np.zeros(labels.size, dtype=np.int8)
    else:
        raw_strata = np.asarray(strata).reshape(-1)
        if raw_strata.size != raw_labels.size:
            raise ValueError("strata must have one value per observation")
        stratum_values = raw_strata[keep]

    raw = scalar_attack_metrics(labels, observations, lower_is_member=lower_is_member)
    observed = float(raw["ks_advantage"])
    scores = -observations if lower_is_member else observations
    order = np.argsort(-scores, kind="stable")
    ordered_scores = scores[order]
    # ROC thresholds cannot split observations tied at the same score.  The
    # last row in each tied block is therefore the exact set of admissible KS
    # evaluation points used by sklearn.metrics.roc_curve.
    threshold_endpoints = np.r_[
        ordered_scores[:-1] != ordered_scores[1:],
        True,
    ]
    ranks = np.arange(1, labels.size + 1, dtype=np.float64)
    n_member = int(np.count_nonzero(labels == 1))
    n_nonmember = int(labels.size - n_member)

    def ordered_ks(permuted_labels: np.ndarray) -> float:
        cumulative_member = np.cumsum(permuted_labels[order], dtype=np.int64)
        difference = (
            cumulative_member / n_member
            - (ranks - cumulative_member) / n_nonmember
        )
        return float(max(0.0, np.max(difference[threshold_endpoints])))

    rng = np.random.default_rng(seed)
    null = np.empty(int(n_permutations), dtype=float)
    unique_strata = np.unique(stratum_values)
    stratum_indices = [
        np.flatnonzero(stratum_values == stratum) for stratum in unique_strata
    ]
    for draw in range(int(n_permutations)):
        permuted = labels.copy()
        for positions in stratum_indices:
            permuted[positions] = rng.permutation(permuted[positions])
        null[draw] = ordered_ks(permuted)
    null_mean = float(null.mean())
    centred_signed = observed - null_mean
    return {
        "n": int(labels.size),
        "n_permutations": int(n_permutations),
        "lower_is_member": bool(lower_is_member),
        "ks_raw": observed,
        "ks_null_mean": null_mean,
        "ks_null_q95": float(np.quantile(null, 0.95)),
        "ks_bias_corrected_signed": float(centred_signed),
        "ks_bias_corrected": float(max(0.0, centred_signed)),
        "permutation_pvalue": float((1 + np.count_nonzero(null >= observed)) / (null.size + 1)),
    }


def heldout_threshold_metrics(
    membership: Any,
    value: Any,
    groups: Any,
    *,
    lower_is_member: bool = True,
    repeats: int = 20,
    test_size: float = 0.3,
    seed: int = 0,
) -> dict[str, float | int | bool | str]:
    """Select a scalar threshold on training groups and audit it on held-out groups.

    Unlike :func:`scalar_attack_metrics`, this estimator never reuses a held-out
    graph to choose its threshold and never falls back to a node-level split.
    """

    if int(repeats) != repeats or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    labels = _binary_membership(membership)
    observations = np.asarray(value, dtype=float).reshape(-1)
    group_values = np.asarray(groups).reshape(-1)
    if labels.size != observations.size or labels.size != group_values.size:
        raise ValueError("membership, values and groups must have equal length")
    keep = np.isfinite(observations)
    labels = labels[keep]
    observations = observations[keep]
    group_values = group_values[keep]
    if labels.size == 0 or np.unique(labels).size != 2:
        raise ValueError("both member and non-member finite observations are required")

    scores = -observations if lower_is_member else observations
    rows: list[tuple[float, float, float, float]] = []
    for repeat in range(int(repeats)):
        split = _valid_group_split(
            labels,
            group_values,
            random_state=int(seed) + 1009 * repeat,
            test_size=float(test_size),
        )
        if split is None:
            continue
        train, test = split
        fpr, tpr, thresholds = sk_metrics.roc_curve(
            labels[train], scores[train], drop_intermediate=False
        )
        best = int(np.argmax(tpr - fpr))
        threshold = float(thresholds[best])
        predicted = scores[test] >= threshold
        member = labels[test] == 1
        nonmember = ~member
        test_tpr = float(predicted[member].mean())
        test_fpr = float(predicted[nonmember].mean())
        rows.append(
            (
                test_tpr - test_fpr,
                float(sk_metrics.roc_auc_score(labels[test], scores[test])),
                threshold,
                float(np.unique(group_values[test]).size),
            )
        )

    if not rows:
        return {
            "applicable": False,
            "reason": "fewer than four usable independent groups",
            "split_strategy": "group_holdout_only_no_fallback",
            "repeats_requested": int(repeats),
            "repeats_valid": 0,
            "heldout_advantage_signed": float("nan"),
            "heldout_advantage": float("nan"),
            "heldout_advantage_std": float("nan"),
            "heldout_auc": float("nan"),
            "heldout_auc_std": float("nan"),
            "threshold_mean": float("nan"),
            "test_groups_mean": float("nan"),
        }

    array = np.asarray(rows, dtype=float)
    signed = array[:, 0]
    return {
        "applicable": True,
        "reason": "",
        "split_strategy": "group_holdout_only_no_fallback",
        "repeats_requested": int(repeats),
        "repeats_valid": int(array.shape[0]),
        "heldout_advantage_signed": float(signed.mean()),
        "heldout_advantage": float(max(0.0, signed.mean())),
        "heldout_advantage_std": float(signed.std(ddof=1)) if signed.size > 1 else 0.0,
        "heldout_auc": float(array[:, 1].mean()),
        "heldout_auc_std": float(array[:, 1].std(ddof=1)) if array.shape[0] > 1 else 0.0,
        "threshold_mean": float(array[:, 2].mean()),
        "test_groups_mean": float(array[:, 3].mean()),
    }


def weighted_scalar_attack_metrics(
    membership: Any,
    value: Any,
    weights: Any,
    *,
    lower_is_member: bool = True,
) -> dict[str, float | int | bool]:
    """Evaluate a scalar attack after transporting both groups with fixed weights."""

    labels = _binary_membership(membership)
    observations = np.asarray(value, dtype=float).reshape(-1)
    # Normalization below is group-specific and in-place; copy so callers can
    # safely reuse a design/matching weight vector for several observations.
    sample_weights = np.asarray(weights, dtype=float).reshape(-1).copy()
    if labels.size != observations.size or labels.size != sample_weights.size:
        raise ValueError("membership, values and weights must have equal length")
    keep = np.isfinite(observations) & np.isfinite(sample_weights) & (sample_weights > 0)
    labels = labels[keep]
    observations = observations[keep]
    sample_weights = sample_weights[keep]
    if labels.size == 0 or np.unique(labels).size != 2:
        raise ValueError("positive finite weight is required in both membership groups")
    for label in (0, 1):
        total = float(sample_weights[labels == label].sum())
        if total <= 0:
            raise ValueError("each membership group must have positive total weight")
        sample_weights[labels == label] /= total

    scores = -observations if lower_is_member else observations
    fpr, tpr, thresholds = sk_metrics.roc_curve(
        labels,
        scores,
        sample_weight=sample_weights,
        drop_intermediate=False,
    )
    differences = tpr - fpr
    best = int(np.argmax(differences))
    result: dict[str, float | int | bool] = {
        "n": int(labels.size),
        "n_member": int(np.count_nonzero(labels == 1)),
        "n_nonmember": int(np.count_nonzero(labels == 0)),
        "lower_is_member": bool(lower_is_member),
        "auc": float(
            sk_metrics.roc_auc_score(labels, scores, sample_weight=sample_weights)
        ),
        "ks_advantage": float(max(0.0, differences[best])),
        "ks_advantage_signed": float(differences[best]),
        "ks_two_sided": float(np.max(np.abs(differences))),
        "ks_threshold_score": float(thresholds[best]),
        "tpr_at_1pct_fpr": _tpr_at_fpr(fpr, tpr, _TPR_LEVELS[0]),
        "tpr_at_5pct_fpr": _tpr_at_fpr(fpr, tpr, _TPR_LEVELS[1]),
    }
    return result


def _valid_group_split(
    labels: np.ndarray,
    groups: np.ndarray,
    random_state: int,
    test_size: float = 0.3,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Try several group holdouts, returning the first two-class split."""

    unique_groups = np.unique(groups)
    if unique_groups.size < 4:
        return None
    # Each class must occur in at least two groups or a meaningful held-group
    # evaluation cannot be guaranteed.
    for label in (0, 1):
        if np.unique(groups[labels == label]).size < 2:
            return None

    for attempt in range(64):
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state + 104729 * attempt,
        )
        train, test = next(splitter.split(np.zeros(labels.size), labels, groups))
        if np.unique(labels[train]).size == 2 and np.unique(labels[test]).size == 2:
            return train, test
    return None


def _stratified_split(labels: np.ndarray, random_state: int) -> tuple[np.ndarray, np.ndarray]:
    counts = np.bincount(labels, minlength=2)
    if np.min(counts) < 2:
        raise ValueError("classifier evaluation requires at least two samples per class")
    test_size = 0.3 if labels.size >= 8 else 0.5
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(splitter.split(np.zeros(labels.size), labels))


def classifier_attack_metrics(
    X: Any,
    membership: Any,
    groups: Any = None,
    seed: int = 0,
    repeats: int = 5,
    allow_sample_fallback: bool = True,
) -> dict[str, float | int | str]:
    """Evaluate a multivariate logistic attack with leakage-safe holdouts.

    Group holdout is used when there are enough groups and both membership
    classes can occur on both sides.  By default the function explicitly falls
    back to a stratified sample holdout.  Confirmatory cross-graph analyses must
    pass ``allow_sample_fallback=False`` so an unusable graph split is reported
    as inapplicable rather than silently changing the independent unit.
    """

    features = np.asarray(X, dtype=float)
    if features.ndim == 1:
        features = features[:, None]
    if features.ndim != 2:
        raise ValueError("X must be a one- or two-dimensional numeric array")
    labels = _binary_membership(membership)
    if features.shape[0] != labels.size:
        raise ValueError("X and membership must contain the same number of rows")
    if int(repeats) != repeats or repeats < 1:
        raise ValueError("repeats must be a positive integer")

    if groups is None:
        group_values = None
    else:
        group_values = np.asarray(groups).reshape(-1)
        if group_values.size != labels.size:
            raise ValueError("groups and membership must have the same length")

    keep = np.all(np.isfinite(features), axis=1)
    features = features[keep]
    labels = labels[keep]
    if group_values is not None:
        # String coding is deterministic and handles numeric, string, and NaN
        # group identifiers without making pandas a hard dependency here.
        group_values = np.asarray([repr(item) for item in group_values[keep]], dtype=str)
    if np.unique(labels).size != 2:
        raise ValueError("both membership classes are required after filtering X")

    records: list[dict[str, float]] = []
    used_group_splits = 0
    used_stratified_splits = 0
    for repeat in range(int(repeats)):
        repeat_seed = int(seed) + repeat
        split = (
            _valid_group_split(labels, group_values, repeat_seed)
            if group_values is not None
            else None
        )
        if split is None:
            if not allow_sample_fallback:
                continue
            train, test = _stratified_split(labels, repeat_seed)
            used_stratified_splits += 1
        else:
            train, test = split
            used_group_splits += 1

        attack = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=repeat_seed,
            ),
        )
        attack.fit(features[train], labels[train])
        probability = attack.predict_proba(features[test])[:, 1]
        record = scalar_attack_metrics(labels[test], probability, lower_is_member=False)
        predicted = (probability >= 0.5).astype(np.int8)
        record["accuracy"] = float(sk_metrics.accuracy_score(labels[test], predicted))
        record["balanced_accuracy"] = float(
            sk_metrics.balanced_accuracy_score(labels[test], predicted)
        )
        records.append({key: float(value) for key, value in record.items() if key in {
            "auc",
            "ks_advantage",
            "tpr_at_1pct_fpr",
            "tpr_at_5pct_fpr",
            "empirical_tv",
            "accuracy",
            "balanced_accuracy",
        }})

    if not records:
        raise ValueError(
            "no valid group-only split; at least four usable groups with both "
            "membership classes are required"
        )

    output: dict[str, float | int | str] = {
        "n": int(labels.size),
        "n_features": int(features.shape[1]),
        "n_dropped_nonfinite": int((~keep).sum()),
        "repeats": int(repeats),
        "group_splits": used_group_splits,
        "stratified_splits": used_stratified_splits,
        "split_strategy": (
            "group"
            if used_group_splits == repeats
            else "stratified"
            if used_stratified_splits == repeats
            else "mixed"
        ),
    }
    for key in records[0]:
        samples = np.asarray([record[key] for record in records], dtype=float)
        mean = float(np.mean(samples))
        output[key] = mean  # convenient alias for the repeated-holdout mean
        output[f"{key}_mean"] = mean
        output[f"{key}_std"] = float(np.std(samples, ddof=1)) if repeats > 1 else 0.0
    return output


def _normality(values: np.ndarray) -> tuple[str, float, float]:
    if values.size < 3 or np.ptp(values) == 0:
        return "unavailable", float("nan"), float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if values.size >= 8:
            result = stats.normaltest(values, nan_policy="omit")
            return "dagostino_k2", float(result.statistic), float(result.pvalue)
        result = stats.shapiro(values)
        return "shapiro", float(result.statistic), float(result.pvalue)


def _qq_correlation(values: np.ndarray) -> float:
    if values.size < 3 or np.ptp(values) == 0:
        return float("nan")
    theoretical, ordered = stats.probplot(values, dist="norm", fit=False)
    return float(np.corrcoef(np.asarray(theoretical), np.asarray(ordered))[0, 1])


def _gmm_bic_delta(values: np.ndarray) -> float:
    """Return BIC(1 component)-BIC(2 components); positive favours a mixture."""

    if values.size < 6 or np.unique(values).size < 2:
        return float("nan")
    scale = float(np.std(values, ddof=0))
    if not np.isfinite(scale) or scale == 0:
        return float("nan")
    standardized = ((values - np.mean(values)) / scale).reshape(-1, 1)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            one = GaussianMixture(
                n_components=1,
                covariance_type="full",
                reg_covar=1e-6,
                n_init=3,
                random_state=0,
            ).fit(standardized)
            two = GaussianMixture(
                n_components=2,
                covariance_type="full",
                reg_covar=1e-6,
                n_init=5,
                random_state=0,
            ).fit(standardized)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return float("nan")
    return float(one.bic(standardized) - two.bic(standardized))


def _sample_diagnostics(values: np.ndarray, prefix: str) -> dict[str, float | int | str]:
    normality_name, normality_statistic, normality_pvalue = _normality(values)
    variance = float(np.var(values, ddof=1)) if values.size >= 2 else float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        skewness = float(stats.skew(values, bias=False)) if values.size >= 3 else float("nan")
        kurtosis = (
            float(stats.kurtosis(values, fisher=True, bias=False))
            if values.size >= 4
            else float("nan")
        )
        if values.size >= 5 and np.ptp(values) > 0:
            anderson_statistic = float(stats.anderson(values, dist="norm").statistic)
        else:
            anderson_statistic = float("nan")
    scale = float(np.std(values, ddof=0)) if values.size else float("nan")
    if values.size >= 3 and np.isfinite(scale) and scale > 0:
        probabilities = (np.arange(values.size) + 0.5) / values.size
        fitted_quantiles = np.mean(values) + scale * stats.norm.ppf(probabilities)
        normalized_wasserstein = float(
            stats.wasserstein_distance(np.sort(values), fitted_quantiles) / scale
        )
    else:
        normalized_wasserstein = float("nan")
    return {
        f"{prefix}_n": int(values.size),
        f"{prefix}_mean": float(np.mean(values)) if values.size else float("nan"),
        f"{prefix}_variance": variance,
        f"{prefix}_normality_test": normality_name,
        f"{prefix}_normality_statistic": normality_statistic,
        f"{prefix}_normality_pvalue": normality_pvalue,
        f"{prefix}_skewness": skewness,
        f"{prefix}_excess_kurtosis": kurtosis,
        f"{prefix}_qq_correlation": _qq_correlation(values),
        f"{prefix}_anderson_statistic": anderson_statistic,
        f"{prefix}_normalized_wasserstein_normal": normalized_wasserstein,
        f"{prefix}_gmm_bic_delta": _gmm_bic_delta(values),
    }


def _diagnostic_record(
    values: np.ndarray,
    membership: np.ndarray,
    scope: str,
    stratum: str,
) -> dict[str, float | int | str]:
    member = values[membership == 1]
    nonmember = values[membership == 0]
    record: dict[str, float | int | str] = {
        "scope": scope,
        "profile_stratum": stratum,
        "n": int(values.size),
    }
    record.update(_sample_diagnostics(member, "member"))
    record.update(_sample_diagnostics(nonmember, "nonmember"))

    member_variance = float(record["member_variance"])
    nonmember_variance = float(record["nonmember_variance"])
    if np.isnan(member_variance) or np.isnan(nonmember_variance):
        variance_ratio = float("nan")
    elif nonmember_variance == 0:
        variance_ratio = 1.0 if member_variance == 0 else float("inf")
    else:
        variance_ratio = member_variance / nonmember_variance
    record["variance_ratio_member_to_nonmember"] = float(variance_ratio)
    record["mean_gap_nonmember_minus_member"] = (
        float(np.mean(nonmember) - np.mean(member))
        if member.size and nonmember.size
        else float("nan")
    )

    if member.size >= 2 and nonmember.size >= 2:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            levene = stats.levene(member, nonmember, center="median")
        record["brown_forsythe_statistic"] = float(levene.statistic)
        record["brown_forsythe_pvalue"] = float(levene.pvalue)
    else:
        record["brown_forsythe_statistic"] = float("nan")
        record["brown_forsythe_pvalue"] = float("nan")

    bic_candidates = np.asarray(
        [record["member_gmm_bic_delta"], record["nonmember_gmm_bic_delta"]],
        dtype=float,
    )
    record["gmm_bic_delta"] = (
        float(np.nanmax(bic_candidates))
        if np.any(np.isfinite(bic_candidates))
        else float("nan")
    )
    return record


def _profile_labels(profile: np.ndarray) -> np.ndarray:
    """Create deterministic categorical or pooled-quantile profile strata."""

    if np.issubdtype(profile.dtype, np.number):
        numeric = profile.astype(float)
        finite = np.isfinite(numeric)
        unique = np.unique(numeric[finite])
        labels = np.full(profile.size, "missing", dtype=object)
        if unique.size <= 8:
            for value in unique:
                labels[finite & (numeric == value)] = f"value={value:.8g}"
            return labels

        quantiles = np.unique(np.quantile(numeric[finite], np.linspace(0.0, 1.0, 6)))
        if quantiles.size <= 2:
            labels[finite] = "all-finite"
            return labels
        # digitize on inner cut points; pooled edges avoid label-conditioned bins.
        bin_ids = np.digitize(numeric[finite], quantiles[1:-1], right=True)
        finite_indices = np.flatnonzero(finite)
        for bin_id in range(quantiles.size - 1):
            left = quantiles[bin_id]
            right = quantiles[bin_id + 1]
            selected = finite_indices[bin_ids == bin_id]
            labels[selected] = f"q{bin_id + 1}:[{left:.6g},{right:.6g}]"
        return labels

    labels = np.empty(profile.size, dtype=object)
    for index, value in enumerate(profile):
        if value is None or (isinstance(value, float) and np.isnan(value)):
            labels[index] = "missing"
        else:
            labels[index] = f"value={value!s}"
    return labels


def distribution_diagnostics(
    values: Any,
    membership: Any,
    profile: Any = None,
) -> list[dict[str, float | int | str]]:
    """Diagnose Gaussian and common-variance assumptions overall and by profile.

    When ``profile`` is continuous it is split into five pooled quantile bins;
    low-cardinality numeric and non-numeric profiles are treated categorically.
    The first record is always the overall diagnostic.  Positive GMM BIC delta
    means a two-component fit is preferred over a single Gaussian.
    """

    labels, observations, _ = _finite_scalar_data(membership, values)
    raw_values = np.asarray(values, dtype=float).reshape(-1)
    finite_values = np.isfinite(raw_values)
    records = [_diagnostic_record(observations, labels, "overall", "all")]
    if profile is None:
        return records

    raw_profile = np.asarray(profile).reshape(-1)
    if raw_profile.size != raw_values.size:
        raise ValueError("profile and values must have the same length")
    filtered_profile = raw_profile[finite_values]
    strata = _profile_labels(filtered_profile)
    # Sorting by display label makes output stable across Python hash seeds.
    for stratum in sorted(np.unique(strata).tolist(), key=str):
        selected = strata == stratum
        record = _diagnostic_record(
            observations[selected],
            labels[selected],
            "profile_stratum",
            str(stratum),
        )
        if np.issubdtype(filtered_profile.dtype, np.number):
            numeric = filtered_profile[selected].astype(float)
            finite = numeric[np.isfinite(numeric)]
            record["profile_mean"] = float(np.mean(finite)) if finite.size else float("nan")
            record["profile_min"] = float(np.min(finite)) if finite.size else float("nan")
            record["profile_max"] = float(np.max(finite)) if finite.size else float("nan")
        records.append(record)
    return records


__all__ = [
    "scalar_attack_metrics",
    "permutation_calibrated_ks",
    "heldout_threshold_metrics",
    "weighted_scalar_attack_metrics",
    "classifier_attack_metrics",
    "distribution_diagnostics",
]
