from __future__ import annotations

import hashlib
import gzip
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .utils import atomic_write_json, environment_manifest


def _git_manifest(path: Path) -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=path,
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
        )
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


class RunArtifacts:
    """Condition-level, resumable artifact writer.

    Each condition is written atomically into its own directory. This avoids
    losing a long grid when a later condition fails and makes ``--resume``
    independent of job ordering.
    """

    def __init__(self, output_root: str | os.PathLike[str], config: dict[str, Any], run_id: str | None = None):
        canonical = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
        config_hash = hashlib.sha256(canonical).hexdigest()[:10]
        if run_id is None:
            run_id = f"{time.strftime('%Y%m%d-%H%M%S')}_{config_hash}"
        self.run_dir = Path(output_root) / run_id
        self.condition_root = self.run_dir / "conditions"
        self.condition_root.mkdir(parents=True, exist_ok=True)
        manifest_path = self.run_dir / "manifest.json"
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as handle:
                existing = json.load(handle)
            existing_hash = existing.get("config_hash")
            if existing_hash is not None and existing_hash != config_hash:
                raise ValueError(
                    f"Run id {run_id!r} already exists with config hash {existing_hash}; "
                    f"refusing to mix it with {config_hash}. To resume that run after a "
                    f"backward-compatible code fix, pass --config "
                    f"{self.run_dir / 'resolved_config.json'} --run-id {run_id} --resume"
                )
        atomic_write_json(self.run_dir / "resolved_config.json", config)
        atomic_write_json(
            manifest_path,
            {
                "run_id": run_id,
                "config_hash": config_hash,
                "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "environment": environment_manifest(),
                "git": _git_manifest(Path(output_root).resolve()),
                "artifact_semantics": {
                    "independent_synthetic_unit": "graph_seed",
                    "real_graph_ci": "conditional block bootstrap; not cross-dataset uncertainty",
                    "empirical_tv": "shared-bin estimator, not exact continuous TV",
                    "classifier_advantage": "achieved held-out lower bound, not Bayes TV",
                },
            },
        )

    def condition_dir(self, experiment: str, condition: str) -> Path:
        return self.condition_root / experiment / condition

    def is_complete(
        self,
        experiment: str,
        condition: str,
        required_versions: dict[str, Any] | None = None,
    ) -> bool:
        directory = self.condition_dir(experiment, condition)
        if not (directory / "_SUCCESS.json").exists():
            return False
        if not required_versions:
            return True
        condition_path = directory / "condition.json"
        if not condition_path.exists():
            return False
        try:
            with condition_path.open("r", encoding="utf-8") as handle:
                existing = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return False
        return all(existing.get(key) == value for key, value in required_versions.items())

    def write_condition(
        self,
        experiment: str,
        condition: str,
        tables: dict[str, pd.DataFrame],
        metadata: dict[str, Any],
    ) -> None:
        target = self.condition_dir(experiment, condition)
        target.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            if frame is None or frame.empty:
                continue
            temporary = target / f".{name}.csv.gz.tmp"
            final = target / f"{name}.csv.gz"
            frame.to_csv(temporary, index=False, compression="gzip")
            os.replace(temporary, final)
        atomic_write_json(target / "condition.json", metadata)
        atomic_write_json(target / "_SUCCESS.json", {"complete": True, "tables": sorted(tables)})

    def aggregate(self) -> dict[str, Path]:
        table_dir = self.run_dir / "tables"
        table_dir.mkdir(parents=True, exist_ok=True)
        grouped: dict[str, list[Path]] = {}
        for success in self.condition_root.glob("*/*/_SUCCESS.json"):
            for csv_path in success.parent.glob("*.csv.gz"):
                grouped.setdefault(csv_path.name.removesuffix(".csv.gz"), []).append(csv_path)
        outputs: dict[str, Path] = {}
        seed_ledger_parts: list[pd.DataFrame] = []
        seed_candidates = (
            "experiment",
            "graph_id",
            "split_id",
            "graph_seed",
            "membership_seed",
            "model_seed",
            "attack_seed",
            "graph_replica",
            "split_replica",
            "mask_replica",
            "model_replica",
        )
        for table, paths in grouped.items():
            ordered_paths = sorted(paths)
            if not ordered_paths:
                continue
            columns: list[str] = []
            for path in ordered_paths:
                for column in pd.read_csv(path, nrows=0).columns:
                    if column not in columns:
                        columns.append(column)
            output = table_dir / f"{table}.csv.gz"
            temporary = table_dir / f".{table}.csv.gz.tmp"
            first_chunk = True
            with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
                for path in ordered_paths:
                    for chunk in pd.read_csv(path, low_memory=False, chunksize=100_000):
                        aligned = chunk.reindex(columns=columns)
                        aligned.to_csv(handle, index=False, header=first_chunk)
                        first_chunk = False
                        if table == "node_records":
                            seed_columns = [
                                column for column in seed_candidates if column in aligned
                            ]
                            seed_ledger_parts.append(
                                aligned[seed_columns].drop_duplicates()
                            )
            os.replace(temporary, output)
            outputs[table] = output
        if seed_ledger_parts:
            ledger = pd.concat(seed_ledger_parts, ignore_index=True, sort=False).drop_duplicates()
            seed_columns = list(ledger.columns)
            ledger = ledger.sort_values(seed_columns, na_position="last")
            ledger_path = table_dir / "seed_ledger.csv.gz"
            ledger.to_csv(ledger_path, index=False, compression="gzip")
            outputs["seed_ledger"] = ledger_path
        atomic_write_json(self.run_dir / "aggregate_manifest.json", {k: str(v) for k, v in outputs.items()})
        return outputs
