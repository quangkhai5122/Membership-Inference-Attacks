from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import product
from math import ceil, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Route-1 output schemas and numerical invariants.")
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def _completed_condition_counts(run_dir: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for success in (run_dir / "conditions").glob("*/*/_SUCCESS.json"):
        counts[success.parent.parent.name] += 1
    return dict(sorted(counts.items()))


def _degree_value(mode: object, n: int) -> float:
    if isinstance(mode, (int, float)):
        return float(mode)
    text = str(mode).lower()
    if text in {"logn", "log_n"}:
        return float(ceil(log(n)))
    if text in {"3logn", "3log_n"}:
        return float(ceil(3 * log(n)))
    if text in {"sqrtn", "sqrt_n"}:
        return float(ceil(sqrt(n)))
    return float(text)


def _expected_condition_counts(config: dict[str, object]) -> dict[str, int]:
    experiments = config.get("experiments", {})
    selected = list(config.get("run_experiments", []))
    result: dict[str, int] = {}

    def section(key: str) -> dict[str, object]:
        value = experiments.get(key, {})
        return value if isinstance(value, dict) else {}

    def enabled(key: str) -> bool:
        return key in selected and bool(section(key).get("enabled", True))

    def replicas(s: dict[str, object], key: str = "graph_replicas") -> int:
        index_key = key.removesuffix("replicas") + "replica_indices"
        if index_key in s:
            return len(s[index_key])
        if key == "graph_replicas" and "replica_indices" in s:
            return len(s["replica_indices"])
        return int(s.get(key, 1))

    if enabled("E1"):
        s = section("E1")
        lambda_count = len(s.get("lambdas", [])) or 2 * len(s.get("abs_lambdas", []))
        result["E1"] = (
            replicas(s)
            * replicas(s, "split_replicas")
            * lambda_count
            * len(s.get("degrees", []))
            * len(s.get("num_nodes", [config.get("synthetic", {}).get("num_nodes")]))
            * len(s.get("membership_units", ["node"]))
            * len(s.get("classifier_variants", ["learned"]))
        )
    if enabled("E2"):
        s = section("E2")
        result["E2"] = (
            replicas(s)
            * replicas(s, "split_replicas")
            * len(s.get("membership_units", []))
            * len(s.get("samplers", []))
            * len(s.get("query_protocols", []))
        )
    if enabled("E3"):
        s = section("E3")
        result["E3"] = (
            replicas(s)
            * replicas(s, "mask_replicas")
            * len(s.get("membership_units", ["label", "node"]))
        )
    if enabled("E4"):
        s = section("E4")
        result["E4"] = (
            replicas(s)
            * len(s.get("num_nodes", [config.get("synthetic", {}).get("num_nodes")]))
            * len(s.get("degrees", [config.get("synthetic", {}).get("avg_degree")]))
            * len(s.get("ridge_etas", [config.get("model", {}).get("ridge")]))
            * len(s.get("membership_units", []))
            * len(s.get("query_protocols", []))
            * len(s.get("aggregations", []))
        )
    if enabled("E5"):
        s = section("E5")
        valid_pairs = sum(
            _degree_value(mode, int(n)) < int(n) - 1
            for n, mode in product(s.get("num_nodes", []), s.get("degree_modes", []))
        )
        result["E5"] = replicas(s) * int(valid_pairs)
    if enabled("E6"):
        s = section("E6")
        synthetic = config.get("synthetic", {})
        lambdas = s.get("lambdas", [synthetic.get("lambda")])
        doses = (
            s.get("target_var_psi_ratios", [])
            if int(s.get("intervention_version", 1)) >= 2
            else s.get("rewire_strengths", [])
        )
        result["E6"] = replicas(s) * len(lambdas) * len(doses)
    if enabled("E7"):
        s = section("E7")
        result["E7"] = (
            replicas(s)
            * replicas(s, "split_replicas")
            * len(s.get("samplers", []))
        )
    if enabled("E8"):
        result["E8"] = 1
    if enabled("E9"):
        s = section("E9")
        result["E9"] = (
            len(s.get("datasets", []))
            * len(s.get("label_modes", []))
            * int(s.get("split_replicas", 1))
            * len(s.get("samplers", []))
            * len(s.get("membership_units", []))
            * len(s.get("query_protocols", []))
        )
    if enabled("E10"):
        s = section("E10")
        if "expected_conditions" in s:
            result["E10"] = int(s["expected_conditions"])
    if enabled("E11"):
        s = section("E11")
        result["E11"] = (
            replicas(s)
            * replicas(s, "split_replicas")
            * len(s.get("num_nodes", [config.get("synthetic", {}).get("num_nodes")]))
            * len(s.get("lambdas", [config.get("synthetic", {}).get("lambda")]))
            * len(s.get("degrees", [config.get("synthetic", {}).get("avg_degree")]))
            * len(s.get("membership_units", ["label", "node"]))
            * len(s.get("samplers", ["uniform"]))
            * len(s.get("models", []))
            * int(s.get("model_replicas", 1))
        )
    return result


def _binary_margin_applicability(frame: pd.DataFrame) -> pd.Series:
    # New artifacts declare an exact binary-signed or multiclass-log-odds
    # bijection. Legacy pilot artifacts predate that field and used an invalid
    # top-two multiclass margin, so only those legacy multiclass rows are scoped
    # out without requiring expensive model retraining.
    applicable = pd.Series(True, index=frame.index)
    declared = pd.Series(False, index=frame.index)
    if "margin_logistic_ks_applicability" in frame:
        values = frame["margin_logistic_ks_applicability"]
        declared = values.notna()
        applicable.loc[declared] = ~values.loc[declared].astype(str).str.startswith(
            "not_applicable"
        )
    legacy = ~declared
    if "label_mode" in frame:
        applicable.loc[legacy] &= ~frame.loc[legacy, "label_mode"].astype(str).str.lower().eq(
            "multiclass"
        )
    if "num_classes" in frame:
        class_count = pd.to_numeric(frame.loc[legacy, "num_classes"], errors="coerce")
        applicable.loc[legacy] &= class_count.isna() | class_count.le(2)
    return applicable


def main() -> None:
    run_dir = Path(parse_args().run_dir)
    checks: list[dict[str, object]] = []
    manifest = run_dir / "manifest.json"
    checks.append({"check": "manifest_exists", "passed": manifest.exists(), "detail": str(manifest)})
    condition_counts = _completed_condition_counts(run_dir)
    completed = int(sum(condition_counts.values()))
    checks.append(
        {
            "check": "completed_conditions",
            "passed": completed > 0,
            "detail": {"total": completed, "by_experiment": condition_counts},
        }
    )
    resolved_path = run_dir / "resolved_config.json"
    skipped_path = run_dir / "tables" / "skipped_conditions.csv.gz"
    if resolved_path.exists() and not skipped_path.exists():
        with resolved_path.open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        expected_counts = _expected_condition_counts(config)
        # A CLI --experiments subset is not stored in the resolved config. Only
        # assert full-grid completeness when the same experiment set is present.
        countable_completed = {
            key: value for key, value in condition_counts.items() if key in expected_counts
        }
        if set(countable_completed) == set(expected_counts):
            expected = int(sum(expected_counts.values()))
            checks.append(
                {
                    "check": "expected_condition_count",
                    "passed": countable_completed == expected_counts,
                    "detail": {
                        "completed_countable": int(sum(countable_completed.values())),
                        "expected": expected,
                        "expected_by_experiment": expected_counts,
                        "dynamic_consumer_conditions": {
                            key: value
                            for key, value in condition_counts.items()
                            if key not in expected_counts
                        },
                    },
                }
            )
    decomposition_path = run_dir / "tables" / "decomposition.csv.gz"
    if decomposition_path.exists():
        frame = pd.read_csv(decomposition_path, low_memory=False)
        telescope = [column for column in frame if column.startswith("telescoping_error_")]
        max_error = float(frame[telescope].abs().to_numpy().max()) if telescope else np.inf
        checks.append({"check": "exact_telescoping", "passed": max_error <= 1e-10, "detail": max_error})
        loo = float(frame["loo_identity_error"].abs().max())
        checks.append({"check": "loo_identity", "passed": loo <= 1e-7, "detail": loo})
    trial_path = run_dir / "tables" / "trial_metrics.csv.gz"
    if trial_path.exists():
        frame = pd.read_csv(trial_path, low_memory=False)
        if "margin_logistic_ks_invariance_error" in frame:
            applicable = _binary_margin_applicability(frame)
            errors = pd.to_numeric(
                frame.loc[applicable, "margin_logistic_ks_invariance_error"],
                errors="coerce",
            ).dropna()
            error = float(errors.abs().max()) if not errors.empty else float("inf")
            checks.append(
                {
                    "check": "margin_logistic_ks_binary",
                    "passed": error <= 1e-12,
                    "detail": {
                        "max_error": error,
                        "applicable_rows": int(applicable.sum()),
                        "excluded_multiclass_rows": int((~applicable).sum()),
                    },
                }
            )
    passed = all(bool(check["passed"]) for check in checks)
    payload = {"passed": passed, "checks": checks}
    with (run_dir / "validation.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    for check in checks:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['check']}: {check['detail']}")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
