from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from source.route1_csbm.profile_adjustment import (
    AdjustmentThresholds,
    adjust_profile_panel,
    optimal_pair_matching,
)


def _profile_panel() -> pd.DataFrame:
    rng = np.random.default_rng(101)
    rows = []
    node_id = 0
    for block in range(8):
        for membership in (0, 1):
            for label in (-1, 1):
                for _ in range(3):
                    x = rng.normal(loc=0.35 * membership + 0.1 * label)
                    rows.append(
                        {
                            "node_id": node_id,
                            "block_id": block,
                            "membership": membership,
                            "class_label": label,
                            "profile": x,
                            "degree": 5.0 + rng.normal(),
                            "propensity": 0.5,
                            "logistic_loss": 0.8 - 0.2 * membership + 0.1 * x,
                        }
                    )
                    node_id += 1
    return pd.DataFrame(rows)


def test_matching_is_one_to_one_and_exact_within_class() -> None:
    frame = _profile_panel()
    first = optimal_pair_matching(frame, ["profile", "degree"], caliper=10.0)
    second = optimal_pair_matching(frame, ["profile", "degree"], caliper=10.0)
    pd.testing.assert_frame_equal(first, second)
    assert first["member_index"].is_unique
    assert first["nonmember_index"].is_unique
    for row in first.itertuples(index=False):
        assert frame.loc[row.member_index, "class_label"] == frame.loc[
            row.nonmember_index, "class_label"
        ]


def test_profile_adjustment_emits_raw_overlap_and_matching_estimands() -> None:
    result = adjust_profile_panel(
        _profile_panel(),
        ["profile", "degree"],
        profile_set="test",
        thresholds=AdjustmentThresholds(
            max_abs_smd=1.0,
            min_ess_fraction=0.01,
            min_match_rate=0.01,
            matching_caliper=10.0,
        ),
        seed=103,
    )
    methods = set(result["adjusted_attack_metrics"]["adjustment_method"])
    assert {"raw", "estimated_overlap", "design_overlap", "optimal_pair_matching"} <= methods
    pairs = result["matching_pairs"]
    assert pairs["member_index"].is_unique
    assert pairs["nonmember_index"].is_unique
    assert {
        "weighted_ks",
        "normalized_wasserstein",
        "variance_ratio_member_to_nonmember",
        "distribution_balance_ok",
    } <= set(result["profile_balance"].columns)
    assert "target_population" in result["adjusted_attack_metrics"]


def test_profile_adjustment_rejects_post_treatment_loss_as_covariate() -> None:
    with pytest.raises(ValueError, match="post-treatment"):
        adjust_profile_panel(
            _profile_panel(),
            ["logistic_loss"],
            profile_set="invalid",
            thresholds=AdjustmentThresholds(),
            seed=107,
        )


def test_crossfit_failure_is_audited_without_aborting_other_adjustments() -> None:
    frame = _profile_panel().copy()
    frame["block_id"] = frame["membership"]
    result = adjust_profile_panel(
        frame,
        ["profile", "degree"],
        profile_set="no_crossfit_overlap",
        thresholds=AdjustmentThresholds(
            max_abs_smd=2.0,
            max_weighted_ks=1.0,
            max_normalized_wasserstein=10.0,
            min_variance_ratio=0.0,
            max_variance_ratio=100.0,
            min_ess_fraction=0.0,
            min_match_rate=0.0,
            matching_caliper=10.0,
        ),
        seed=109,
    )
    methods = set(result["adjusted_attack_metrics"]["adjustment_method"])
    assert "estimated_overlap" not in methods
    assert {"raw", "design_overlap", "optimal_pair_matching"} <= methods
    assert not result["adjusted_attack_metrics"]["propensity_crossfit_ok"].any()
