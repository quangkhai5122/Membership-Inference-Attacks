from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Must precede imports that can initialize Torch/CUDA. The neural adapter also
# guards this invariant for library callers.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from source.route1_csbm.artifacts import RunArtifacts
from source.route1_csbm.config import apply_overrides, load_config
from source.route1_csbm.experiments import normalize_experiment_list, run_suite


STAGES = {
    "core": ["E1", "E3"],
    "decomposition": ["E4"],
    "heterogeneity": ["E6"],
    "selection": ["E2", "E7"],
    "architectures": ["E11"],
    "adjustment": ["E10"],
    "uncertainty": ["E8"],
    "real": ["E9"],
}


def _parse_shard(value: str | None) -> tuple[int, int] | None:
    if value is None:
        return None
    try:
        index_text, count_text = value.split("/", 1)
        index, count = int(index_text), int(count_text)
    except (ValueError, AttributeError) as exc:
        raise argparse.ArgumentTypeError("--replica-shard must be INDEX/COUNT") from exc
    if count < 1 or index < 0 or index >= count:
        raise argparse.ArgumentTypeError("replica shard requires 0 <= INDEX < COUNT")
    return index, count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run preregistered Route-1 research stages with resumable graph replicas."
    )
    parser.add_argument("--config", default="configs/route1/factorial.yaml")
    parser.add_argument(
        "--stage",
        choices=["all", *STAGES],
        default="all",
        help="A scientific stage; consumers adjustment/uncertainty should run after producers.",
    )
    parser.add_argument("--experiments", default=None, help="Explicit comma-separated override.")
    parser.add_argument("--replica-shard", default=None, help="Sequential shard INDEX/COUNT, e.g. 0/3.")
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    persisted_config = apply_overrides(load_config(config_path), args.overrides)
    runtime_config = copy.deepcopy(persisted_config)
    if args.experiments:
        experiments = normalize_experiment_list(args.experiments.split(","))
    elif args.stage == "all":
        experiments = normalize_experiment_list(persisted_config.get("run_experiments", []))
    else:
        experiments = [
            key for key in STAGES[args.stage] if key in persisted_config.get("experiments", {})
        ]
    shard = _parse_shard(args.replica_shard)
    if shard is not None:
        if any(key in {"E8", "E10"} for key in experiments):
            raise SystemExit("consumer stages E8/E10 cannot be replica-sharded")
        index, count = shard
        for key in experiments:
            section = runtime_config["experiments"].get(key, {})
            if "graph_replicas" not in section:
                continue
            total = int(section["graph_replicas"])
            section["replica_indices"] = [replica for replica in range(total) if replica % count == index]
    if args.resume and not args.run_id:
        raise SystemExit("--resume requires --run-id")
    artifacts = RunArtifacts(
        ROOT / persisted_config["output_root"], persisted_config, run_id=args.run_id
    )
    print(f"Run directory: {artifacts.run_dir}")
    print(f"Stage: {args.stage}; experiments: {','.join(experiments)}")
    if shard is not None:
        print(f"Replica shard: {shard[0]}/{shard[1]} (run shards sequentially for one run-id)")
    run_suite(
        runtime_config,
        artifacts,
        experiments,
        resume=args.resume,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"Completed: {artifacts.run_dir}")


if __name__ == "__main__":
    main()
