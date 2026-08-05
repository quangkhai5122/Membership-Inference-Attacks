from __future__ import annotations

import argparse
import csv
import os
import time
from itertools import product
from typing import Iterable

from synthetic import REGIMES, SyntheticConfig, evaluate_regime, fit_linearized_gcn, generate_graph


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthetic CSBM study for homophily-gap membership leakage.")
    parser.add_argument("--output_dir", type=str, default="results/homophily_gap")
    parser.add_argument("--num_nodes", type=int, default=600)
    parser.add_argument("--feature_dim", type=int, default=16)
    parser.add_argument("--train_ratio", type=float, default=0.5)
    parser.add_argument("--avg_degrees", type=parse_float_list, default=parse_float_list("4,8,16"))
    parser.add_argument("--global_homophilies", type=parse_float_list, default=parse_float_list("0.55,0.65,0.75"))
    parser.add_argument("--rho_gaps", type=parse_float_list, default=parse_float_list("0.0,0.1,0.2,0.3"))
    parser.add_argument("--feature_signals", type=parse_float_list, default=parse_float_list("0.5,1.0,1.5"))
    parser.add_argument("--feature_noise", type=float, default=1.0)
    parser.add_argument("--samplings", type=parse_str_list, default=parse_str_list("random,snowball"))
    parser.add_argument("--seeds", type=parse_int_list, default=parse_int_list("1000,1001,1002"))
    parser.add_argument("--regimes", type=parse_str_list, default=parse_str_list(",".join(REGIMES)))
    return parser.parse_args()


def fieldnames() -> list[str]:
    return [
        "seed",
        "sampling",
        "num_nodes",
        "feature_dim",
        "train_ratio",
        "avg_degree_target",
        "global_homophily_target",
        "rho_gap_target",
        "feature_signal",
        "feature_noise",
        "target_member_rho",
        "target_nonmember_rho",
        "regime",
        "global_edge_homophily",
        "member_local_homophily",
        "nonmember_local_homophily",
        "member_rho",
        "nonmember_rho",
        "rho_gap",
        "member_avg_degree",
        "nonmember_avg_degree",
        "psi_member",
        "psi_nonmember",
        "psi_gap",
        "member_margin_mean",
        "nonmember_margin_mean",
        "margin_gap",
        "member_loss_mean",
        "nonmember_loss_mean",
        "loss_gap",
        "loss_std",
        "gaussian_adv_from_loss_gap",
        "theory_proxy_loss_gap",
        "theory_proxy_attack_adv",
        "attack_auc",
        "attack_adv",
    ]


def write_rows(path: str, rows: Iterable[dict[str, object]]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames())
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    run_dir = os.path.join(args.output_dir, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    results_path = os.path.join(run_dir, "results.csv")
    rows: list[dict[str, object]] = []

    combos = product(
        args.seeds,
        args.samplings,
        args.avg_degrees,
        args.global_homophilies,
        args.rho_gaps,
        args.feature_signals,
    )
    for seed, sampling, avg_degree, global_homophily, rho_gap, feature_signal in combos:
        if sampling == "snowball" and rho_gap != 0.0:
            continue
        effective_gap = rho_gap if sampling == "random" else 0.0
        config = SyntheticConfig(
            num_nodes=args.num_nodes,
            feature_dim=args.feature_dim,
            train_ratio=args.train_ratio,
            avg_degree=avg_degree,
            global_homophily=global_homophily,
            rho_gap=effective_gap,
            feature_signal=feature_signal,
            feature_noise=args.feature_noise,
            sampling=sampling,
            seed=seed,
        )
        graph = generate_graph(config)
        model = fit_linearized_gcn(graph)
        for regime in args.regimes:
            stats = evaluate_regime(graph, model, regime, config)
            rows.append(
                {
                    "seed": seed,
                    "sampling": sampling,
                    "num_nodes": args.num_nodes,
                    "feature_dim": args.feature_dim,
                    "train_ratio": args.train_ratio,
                    "avg_degree_target": avg_degree,
                    "global_homophily_target": global_homophily,
                    "rho_gap_target": effective_gap,
                    "feature_signal": feature_signal,
                    "feature_noise": args.feature_noise,
                    "target_member_rho": graph.target_member_rho,
                    "target_nonmember_rho": graph.target_nonmember_rho,
                    **stats,
                }
            )
        write_rows(results_path, rows)
        print(
            f"seed={seed} sampling={sampling} degree={avg_degree:g} "
            f"h={global_homophily:g} gap={effective_gap:g} signal={feature_signal:g}"
        )
    print(results_path)


if __name__ == "__main__":
    main()
