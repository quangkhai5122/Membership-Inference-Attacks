from __future__ import annotations

import numpy as np
import pytest

from source.route1_csbm.counterfactuals import OBSERVATIONS, decompose_target
from source.route1_csbm.csbm import CSBMConfig, generate_csbm
from source.route1_csbm.membership import sample_membership
from source.route1_csbm.types import MembershipDesign


def _world():
    graph = generate_csbm(CSBMConfig(num_nodes=80, feature_dim=5, avg_degree=8, lambda_value=0.4, seed=31))
    label = sample_membership(graph, train_ratio=0.5, sampler="uniform", unit="label", seed=37)
    node = sample_membership(graph, train_ratio=0.5, sampler="uniform", unit="node", seed=37)
    return graph, label, node


def test_membership_unit_does_not_change_sampler_mask() -> None:
    _, label, node = _world()
    np.testing.assert_array_equal(label.member_mask, node.member_mask)


@pytest.mark.parametrize(
    "sampler",
    ["uniform", "degree_biased", "profile_biased", "snowball"],
)
def test_all_pilot_membership_samplers_construct_valid_designs(sampler: str) -> None:
    graph, _, _ = _world()
    design = sample_membership(
        graph,
        train_ratio=0.5,
        sampler=sampler,
        unit="label",
        seed=41,
        bias_strength=1.5,
    )
    assert int(design.member_mask.sum()) == graph.num_nodes // 2
    if sampler == "snowball":
        assert np.all(np.isnan(design.propensity))
    else:
        assert np.all(np.isfinite(design.propensity))
        assert np.all((design.propensity >= 0.0) & (design.propensity <= 1.0))
        assert np.isclose(design.propensity.sum(), design.member_mask.sum())


def test_propensity_validation_rejects_partial_unknown_and_infinity() -> None:
    mask = np.array([True, False])
    with pytest.raises(ValueError, match="fully known or fully unknown"):
        MembershipDesign(mask, "custom", "label", np.array([0.5, np.nan]), "split", 1)
    with pytest.raises(ValueError, match="infinities"):
        MembershipDesign(mask, "custom", "label", np.array([0.5, np.inf]), "split", 1)


def test_exact_decomposition_and_loo_identity() -> None:
    graph, _, membership = _world()
    target = int(np.flatnonzero(membership.member_mask)[0])
    row = decompose_target(graph, membership, target, ridge=0.1, query_protocol="full_symmetric")
    assert row["loo_identity_error"] < 1e-8
    assert row["sherman_coef_error"] < 1e-8
    for observation in OBSERVATIONS:
        assert abs(row[f"telescoping_error_{observation}"]) < 1e-10


def test_label_membership_has_zero_graph_component() -> None:
    graph, membership, _ = _world()
    target = int(np.flatnonzero(membership.member_mask)[0])
    row = decompose_target(graph, membership, target, ridge=0.1, query_protocol="full_symmetric")
    for observation in OBSERVATIONS:
        assert abs(row[f"graph_exact_{observation}"]) < 1e-12
        assert abs(row[f"query_exact_{observation}"]) < 1e-12
