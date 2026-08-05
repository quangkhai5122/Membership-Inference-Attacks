from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from source.route1_csbm.artifacts import RunArtifacts
from source.route1_csbm.config import apply_overrides, load_config
from source.route1_csbm.experiments import EXPERIMENTS, normalize_experiment_list, run_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Route-1 CSBM distributional MIA validation suite."
    )
    parser.add_argument("--config", default="configs/route1/smoke.yaml")
    parser.add_argument(
        "--experiments",
        default=None,
        help="Comma-separated E1..E11. Defaults to config.run_experiments.",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override dotted config key, e.g. --set synthetic.num_nodes=1000")
    parser.add_argument("--run-id", default=None, help="Stable run id; required to resume an existing run.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--list-experiments", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_experiments:
        for key, name in EXPERIMENTS.items():
            print(f"{key}: {name}")
        return
    config = apply_overrides(load_config(ROOT / args.config), args.overrides)
    if args.experiments:
        experiments = normalize_experiment_list(args.experiments.split(","))
    else:
        experiments = normalize_experiment_list(config.get("run_experiments", list(EXPERIMENTS)))
    if args.resume and not args.run_id:
        raise SystemExit("--resume requires --run-id so the existing condition directory is unambiguous")
    artifacts = RunArtifacts(ROOT / config["output_root"], config, run_id=args.run_id)
    print(f"Run directory: {artifacts.run_dir}")
    run_suite(config, artifacts, experiments, resume=args.resume, dry_run=args.dry_run)
    if not args.dry_run:
        print(f"Completed: {artifacts.run_dir}")


if __name__ == "__main__":
    main()
