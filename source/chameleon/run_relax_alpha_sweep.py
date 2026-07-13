from __future__ import annotations

import argparse
import csv
import os
import time
from typing import Dict, List

import pandas as pd
import torch

from dataset import build_split, load_chameleon, set_seed
from run_experiments import (
    REGIMES,
    build_summary,
    evaluate_regime,
    model_metadata,
    parse_csv_list,
    save_model,
    str2bool,
    train_target_model,
)


def parse_float_list(value: str) -> List[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def alpha_tag(alpha: float) -> str:
    return f"alpha_{alpha:g}".replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep RelaxLoss alpha values on Chameleon GNNs.")
    parser.add_argument("--data_root", type=str, default="data/chameleon/geom_gcn/raw")
    parser.add_argument("--output_dir", type=str, default="results/chameleon_relax_alpha")
    parser.add_argument("--models", type=parse_csv_list, default=parse_csv_list("gcn,graphsage,gat"))
    parser.add_argument("--samplings", type=parse_csv_list, default=parse_csv_list("random,snowball"))
    parser.add_argument("--relax_alphas", type=parse_float_list, default=parse_float_list("0.3,0.5,0.8,1.0,1.2"))
    parser.add_argument("--train_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--dropout_defense", type=float, default=0.7)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--relax_upper", type=float, default=0.9)
    parser.add_argument("--relax_flatten_only_wrong", type=str2bool, default=False)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--confidence_penalty", type=float, default=0.1)
    parser.add_argument("--geir_warmup_epochs", type=int, default=30)
    parser.add_argument("--geir_alpha_ema_decay", type=float, default=0.9)
    parser.add_argument("--geir_consistency_weight", type=float, default=1.0)
    parser.add_argument("--geir_edge_drop_rate", type=float, default=0.3)
    parser.add_argument("--attack_known_ratio", type=float, default=0.8)
    parser.add_argument("--attack_repeats", type=int, default=3)
    parser.add_argument("--attack_epochs", type=int, default=300)
    parser.add_argument("--attack_lr", type=float, default=1e-3)
    parser.add_argument("--attack_hidden_dim", type=int, default=64)
    parser.add_argument("--attack_edge_drop_rate", type=float, default=0.3)
    parser.add_argument("--include_exposure_attack", type=str2bool, default=True)
    parser.add_argument("--save_models", type=str2bool, default=True)
    parser.add_argument("--include_no_defense", type=str2bool, default=True)
    return parser.parse_args()


def write_rows(path: str, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def checkpoint_dir(defense: str, alpha: float | None) -> str:
    if defense == "no_defense":
        return defense
    if defense == "relaxloss" and alpha is not None:
        return os.path.join(defense, alpha_tag(alpha))
    raise ValueError(f"Unsupported checkpoint request: defense={defense}, alpha={alpha}")


def sweep_fieldnames() -> list[str]:
    return [
        "dataset",
        "seed",
        "train_ratio",
        "sampling",
        "model",
        "defense",
        "relax_alpha",
        "regime",
        "edge_homophily",
        "adaptive_alpha_hat",
        "relax_active_epochs",
        "geir_train_js_mean",
        "train_acc",
        "test_acc",
        "perf_gap_pct",
        "member_loss_mean",
        "nonmember_loss_mean",
        "loss_gap",
        "attack_auc_mean",
        "attack_auc_std",
        "attack_adv_mean",
        "attack_adv_std",
        "attack_acc_mean",
        "attack_acc_std",
        "exposure_attack_auc_mean",
        "exposure_attack_auc_std",
        "exposure_attack_adv_mean",
        "exposure_attack_adv_std",
        "exposure_attack_acc_mean",
        "exposure_attack_acc_std",
        "posterior_js_clean_drop_mean",
        "posterior_js_clean_self_mean",
        "posterior_js_drop_self_mean",
    ]


def train_and_record(
    args: argparse.Namespace,
    data,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    sampling: str,
    model_name: str,
    defense: str,
    alpha: float | None,
    output_dir: str,
    device: torch.device,
) -> List[Dict[str, object]]:
    args.relax_alpha = alpha
    set_seed(args.seed)
    suffix = "" if alpha is None else f" alpha={alpha:g}"
    print(f"Training model={model_name} defense={defense}{suffix} sampling={sampling}")
    model, diagnostics = train_target_model(model_name, defense, data, train_mask, args, device)
    if args.save_models:
        metadata = model_metadata(model_name, defense, args, diagnostics)
        metadata["sampling"] = sampling
        metadata["relax_alpha"] = alpha
        path = os.path.join(output_dir, "models", sampling, checkpoint_dir(defense, alpha), f"{model_name}.pt")
        save_model(model, path, metadata)

    rows = []
    for regime in REGIMES:
        stats = evaluate_regime(model, data, train_mask, test_mask, regime, args, device)
        row = {
            "dataset": "Chameleon",
            "seed": args.seed,
            "train_ratio": args.train_ratio,
            "sampling": sampling,
            "model": model_name,
            "defense": defense,
            "relax_alpha": alpha,
            "regime": regime,
            "edge_homophily": args.edge_homophily,
            **diagnostics,
            **stats,
        }
        rows.append(row)
        print(
            f"  {regime}: test_acc={stats['test_acc']:.4f}, "
            f"auc={stats['attack_auc_mean']:.4f}, adv={stats['attack_adv_mean']:.4f}, "
            f"exposure_adv={stats['exposure_attack_adv_mean']:.4f}"
        )
    return rows


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_chameleon(args.data_root)
    run_name = time.strftime("%Y%m%d-%H%M%S")
    output_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "results.csv")
    summary_path = os.path.join(output_dir, "summary.csv")
    print(f"Device: {device}")
    print(f"Loaded Chameleon: nodes={data.num_nodes}, features={data.num_features}, classes={data.num_classes}")
    print(f"Relax alpha sweep: {args.relax_alphas}")
    print(f"Writing results to {results_path}")
    src, dst = data.edge_index
    args.edge_homophily = float((data.y[src] == data.y[dst]).float().mean().item())
    print(f"Edge homophily: {args.edge_homophily:.4f}")
    rows: List[Dict[str, object]] = []

    for sampling in args.samplings:
        train_idx, test_idx, train_mask, test_mask = build_split(data, sampling, args.train_ratio, args.seed)
        print(f"Split {sampling}: train={len(train_idx)}, test={len(test_idx)}")
        for model_name in args.models:
            if args.include_no_defense:
                rows.extend(train_and_record(args, data, train_mask, test_mask, sampling, model_name, "no_defense", None, output_dir, device))
                write_rows(results_path, sweep_fieldnames(), rows)
                build_summary(rows).to_csv(summary_path, index=False)
            for alpha in args.relax_alphas:
                rows.extend(train_and_record(args, data, train_mask, test_mask, sampling, model_name, "relaxloss", alpha, output_dir, device))
                write_rows(results_path, sweep_fieldnames(), rows)
                build_summary(rows).to_csv(summary_path, index=False)
    print(f"Done. Results: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()



