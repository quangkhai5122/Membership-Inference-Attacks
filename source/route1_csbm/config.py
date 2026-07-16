from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        # Resolved configs are JSON. Parsing them as YAML changes scientific
        # notation such as ``1e-06`` into strings under PyYAML and therefore
        # changes the config hash, breaking the documented --resume workflow.
        payload = json.load(handle) if config_path.suffix.lower() == ".json" else yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError("Experiment config must be a YAML mapping")
    validate_config(payload)
    return payload


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    resolved = copy.deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Override must be key=value, got {override!r}")
        key, raw_value = override.split("=", 1)
        path = [part for part in key.split(".") if part]
        if not path:
            raise ValueError(f"Invalid empty override key: {override!r}")
        cursor: dict[str, Any] = resolved
        for part in path[:-1]:
            current = cursor.get(part)
            if current is None:
                current = {}
                cursor[part] = current
            if not isinstance(current, dict):
                raise ValueError(f"Cannot descend through non-mapping config key {part!r}")
            cursor = current
        cursor[path[-1]] = yaml.safe_load(raw_value)
    validate_config(resolved)
    return resolved


def validate_config(config: dict[str, Any]) -> None:
    required = ["seed", "output_root", "synthetic", "membership", "model", "statistics", "experiments"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Config is missing keys: {missing}")
    synthetic = config["synthetic"]
    if int(synthetic["num_nodes"]) < 16:
        raise ValueError("synthetic.num_nodes must be at least 16")
    if int(synthetic["feature_dim"]) < 1:
        raise ValueError("synthetic.feature_dim must be positive")
    if not -1.0 <= float(synthetic["lambda"]) <= 1.0:
        raise ValueError("synthetic.lambda must lie in [-1,1]")
    if not 0.0 < float(config["membership"]["train_ratio"]) < 1.0:
        raise ValueError("membership.train_ratio must lie in (0,1)")
    if float(config["model"]["ridge"]) < 0:
        raise ValueError("model.ridge must be nonnegative")
    for key in config["experiments"]:
        if key not in {f"E{index}" for index in range(1, 12)}:
            raise ValueError(f"Unknown experiment config section: {key}")
