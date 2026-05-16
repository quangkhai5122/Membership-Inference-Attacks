from __future__ import annotations

import argparse
import os
import sys
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
if FILE_DIR not in sys.path:
    sys.path.append(FILE_DIR)

from dataset import build_split, edge_index_for_regime, load_chameleon
from plot_loss_histograms import build_target_model, compute_losses, load_checkpoint, loss_auc, normalized_hist, stat_box
from run_relax_alpha_sweep import alpha_tag, parse_float_list


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot three-panel loss histograms from a RelaxLoss alpha sweep.")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="data/chameleon/geom_gcn/raw")
    parser.add_argument("--samplings", type=parse_csv_list, default=parse_csv_list("random,snowball"))
    parser.add_argument("--models", type=parse_csv_list, default=parse_csv_list("gcn,graphsage,gat"))
    parser.add_argument("--alphas", type=parse_float_list, default=parse_float_list("0.5,1.0"))
    parser.add_argument("--regimes", type=parse_csv_list, default=parse_csv_list("orig"))
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--x_max", type=float, default=None)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--dropout_defense", type=float, default=0.7)
    parser.add_argument("--gat_heads", type=int, default=4)
    return parser.parse_args()


def run_value(df: pd.DataFrame, column: str, default):
    if column in df.columns and not df[column].dropna().empty:
        value = df[column].dropna().iloc[0]
        return value.item() if hasattr(value, "item") else value
    return default


def model_path(run_dir: str, sampling: str, defense: str, model: str, alpha: float | None = None) -> str:
    if defense == "no_defense":
        return os.path.join(run_dir, "models", sampling, "no_defense", f"{model}.pt")
    if defense == "relaxloss" and alpha is not None:
        return os.path.join(run_dir, "models", sampling, "relaxloss", alpha_tag(alpha), f"{model}.pt")
    raise ValueError(f"Unsupported model path request: {defense}, {alpha}")


def plot_one(args: argparse.Namespace, df: pd.DataFrame, data, sampling: str, model_name: str, regime: str, device: torch.device) -> str:
    subset = df[(df["sampling"] == sampling) & (df["model"] == model_name)]
    if subset.empty:
        raise ValueError(f"No rows for sampling={sampling}, model={model_name}")
    seed = int(run_value(subset, "seed", 1000))
    train_ratio = float(run_value(subset, "train_ratio", 0.5))
    _, _, train_mask, test_mask = build_split(data, sampling, train_ratio, seed)
    edge_eval = edge_index_for_regime(data.edge_index, train_mask, regime)

    panel_specs = [("no_defense", None, "No defense")]
    panel_specs.extend(("relaxloss", alpha, f"RelaxLoss (alpha={alpha:g})") for alpha in args.alphas)
    fig, axes = plt.subplots(1, len(panel_specs), figsize=(4.6 * len(panel_specs), 4.1), squeeze=False)
    stats = []

    for idx, (defense, alpha, label) in enumerate(panel_specs):
        path = model_path(args.run_dir, sampling, defense, model_name, alpha)
        state_dict, metadata = load_checkpoint(path)
        shim_args = argparse.Namespace(model=model_name, hidden_dim=args.hidden_dim, gat_heads=args.gat_heads, dropout=args.dropout, dropout_defense=args.dropout_defense)
        target = build_target_model(defense, data, state_dict, metadata, shim_args, device)
        member_losses, nonmember_losses = compute_losses(target, data, edge_eval, train_mask, test_mask, device)
        auc = loss_auc(member_losses, nonmember_losses)
        all_losses = np.concatenate([member_losses, nonmember_losses])
        xmax = args.x_max if args.x_max is not None else float(np.quantile(all_losses, 0.995))
        xmax = max(xmax, 1e-6)
        bins = np.linspace(0.0, xmax, args.bins + 1)
        ax = axes[0, idx]
        normalized_hist(ax, nonmember_losses, bins, "#1f77b4", "non-member")
        normalized_hist(ax, member_losses, bins, "#2ca02c", "member")
        ax.axvline(nonmember_losses.mean(), color="#1f77b4", linestyle="--", linewidth=0.8)
        ax.axvline(member_losses.mean(), color="#2ca02c", linestyle="--", linewidth=0.8)
        stat_box(ax, nonmember_losses, "#1f77b4", "non", (0.58, 0.74))
        stat_box(ax, member_losses, "#2ca02c", "mem", (0.58, 0.49))
        ax.text(0.03, 0.95, f"Loss AUC={auc:.3f}", transform=ax.transAxes, va="top", fontsize=9)
        ax.set_title(f"({chr(ord('a') + idx)}) {label}", y=-0.28, fontsize=12)
        ax.set_xlabel("loss")
        if idx == 0:
            ax.set_ylabel("normalized frequency")
        ax.set_xlim(0.0, xmax)
        ax.legend(loc="upper right", fontsize=9)
        stats.append({
            "sampling": sampling,
            "model": model_name,
            "regime": regime,
            "defense": defense,
            "relax_alpha": alpha,
            "member_mean": float(member_losses.mean()),
            "member_var": float(member_losses.var()),
            "nonmember_mean": float(nonmember_losses.mean()),
            "nonmember_var": float(nonmember_losses.var()),
            "loss_auc": auc,
        })

    fig.suptitle(f"Loss histograms - Chameleon - {sampling} - {model_name} - {regime}", y=1.02)
    fig.tight_layout()
    plots_dir = os.path.join(args.run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    output = os.path.join(plots_dir, f"relax_alpha_loss_hist_{sampling}_{model_name}_{regime}.png")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(stats).to_csv(os.path.splitext(output)[0] + ".csv", index=False)
    return output


def main() -> None:
    args = parse_args()
    df = pd.read_csv(os.path.join(args.run_dir, "results.csv"))
    data = load_chameleon(args.data_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for sampling in args.samplings:
        for model_name in args.models:
            for regime in args.regimes:
                print(plot_one(args, df, data, sampling, model_name, regime, device))


if __name__ == "__main__":
    main()


