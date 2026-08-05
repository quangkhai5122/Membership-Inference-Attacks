from __future__ import annotations

import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from source.route1_csbm.csbm import CSBMConfig, generate_csbm
from source.route1_csbm.engine import make_membership
from source.route1_csbm.neural_models import NeuralModelSpec, train_and_infer


def test_cublas_workspace_is_configured_before_neural_training() -> None:
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] in {":4096:8", ":16:8"}


def test_strict_cpu_training_records_reproducibility_policy() -> None:
    graph = generate_csbm(
        CSBMConfig(
            num_nodes=32,
            feature_dim=4,
            avg_degree=5,
            lambda_value=0.3,
            seed=1701,
        )
    )
    membership = make_membership(
        graph,
        sampler="uniform",
        unit="node",
        train_ratio=0.5,
        split_seed=1703,
        bias_strength=1.0,
        propensity_mc_draws=8,
    )
    try:
        logits_first, _, diagnostics = train_and_infer(
            graph,
            membership,
            NeuralModelSpec(
                family="linear_ce",
                hidden_dim=4,
                epochs=1,
                dropout=0.0,
                device="cpu",
                determinism="strict",
            ),
            seed=1709,
        )
        logits_second, _, second_diagnostics = train_and_infer(
            graph,
            membership,
            NeuralModelSpec(
                family="linear_ce",
                hidden_dim=4,
                epochs=1,
                dropout=0.0,
                device="cpu",
                determinism="strict",
            ),
            seed=1709,
        )
        np.testing.assert_array_equal(logits_first, logits_second)
        assert diagnostics["determinism_policy"] == "strict"
        assert diagnostics["deterministic_algorithms_enabled"] is True
        assert diagnostics["deterministic_algorithms_warn_only"] is False
        assert diagnostics["cublas_workspace_config"] in {":4096:8", ":16:8"}
        assert diagnostics["tf32_disabled"] is True
        assert second_diagnostics["determinism_policy"] == "strict"
    finally:
        torch.use_deterministic_algorithms(False)
