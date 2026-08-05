from __future__ import annotations

import json

import pandas as pd

from scripts.validate_route1_run import (
    _binary_margin_applicability,
    _expected_condition_counts,
)
from source.route1_csbm.config import load_config


def test_pilot_expected_condition_count_is_full_776() -> None:
    config = load_config("configs/route1/pilot.yaml")
    counts = _expected_condition_counts(config)
    assert counts == {
        "E1": 150,
        "E2": 144,
        "E3": 100,
        "E4": 24,
        "E5": 75,
        "E6": 50,
        "E7": 40,
        "E8": 1,
        "E9": 192,
    }
    assert sum(counts.values()) == 776


def test_margin_loss_ks_invariant_excludes_multiclass_only() -> None:
    frame = pd.DataFrame(
        {
            "experiment": ["E1", "E9", "E9"],
            "label_mode": [None, "binary_top2", "multiclass"],
            "num_classes": [None, 2, 5],
        }
    )
    assert _binary_margin_applicability(frame).tolist() == [True, True, False]


def test_declared_multiclass_log_odds_margin_is_applicable() -> None:
    frame = pd.DataFrame(
        {
            "label_mode": ["multiclass"],
            "num_classes": [5],
            "margin_logistic_ks_applicability": ["applicable_exact_bijection"],
        }
    )
    assert _binary_margin_applicability(frame).tolist() == [True]


def test_resolved_json_preserves_scientific_notation_type(tmp_path) -> None:
    config = load_config("configs/route1/research_smoke.yaml")
    path = tmp_path / "resolved_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    resolved = load_config(path)
    assert isinstance(resolved["analysis"]["parity"]["sesoi_absolute_effect"], float)
