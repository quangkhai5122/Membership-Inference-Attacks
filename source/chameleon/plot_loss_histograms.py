
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
if FILE_DIR not in sys.path:
    sys.path.append(FILE_DIR)

from dataset import build_split, edge_index_for_regime, load_chameleon
from models import build_model

DEFENSE_LABELS = {
    "no_defense": "No defense",
    "vanilla": "No defense",
    "none": "No defense",
    "relaxloss": "RelaxLoss",
    "label_smoothing": "Label smoothing",
    "confidence_penalty": "Confidence penalty",
    "dropout": "Dropout",
}


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot member/non-member CE loss histograms for Chameleon target models.")
    parser.add_argument("--run_dir", type=str, required=True, help="Run directory containing results.csv and models/.")
    parser.add_argument("--data_root", type=str, default="data/chameleon/geom_gcn/raw")
    parser.add_argument("--sampling", type=str, default="random", choices=["random", "snowball"])
    parser.add_argument("--model", type=str, default="gcn", choices=["gcn", "graphsage", "gat"])
    parser.add_argument("--defenses", type=parse_csv_list, default=parse_csv_list("no_defense,relaxloss"))
    parser.add_argument("--regime", type=str, default="orig", choices=["orig", "all_edges", "no_graph"])
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--bins", type=int, default=50)
    parser.add_argument("--x_max", type=float, default=None, help="Optional fixed x-axis maximum.")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Fallback for old checkpoints without metadata.")
    parser.add_argument("--dropout", type=float, default=0.5, help="Fallback for old checkpoints without metadata.")
    parser.add_argument("--dropout_defense", type=float, default=0.7, help="Fallback for old checkpoints without metadata.")
    parser.add_argument("--gat_heads", type=int, default=4, help="Fallback for old checkpoints without metadata.")
    parser.add_argument("--alpha_labels", type=parse_csv_list, default=None, help="Optional labels aligned with --defenses.")
    return parser.parse_args()


def _get_run_value(results: pd.DataFrame, column: str, default):
    if column in results.columns and len(results[column].dropna()) > 0:
        value = results[column].dropna().iloc[0]
        return value.item() if hasattr(value, "item") else value
    return default


def load_checkpoint(path: str) -> tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"], ckpt.get("metadata", {}) or {}
    return ckpt, {}


def build_target_model(defense: str, data, state_dict: Dict[str, torch.Tensor], metadata: Dict[str, object], args: argparse.Namespace, device: torch.device):
    hidden_dim = int(metadata.get("hidden_dim", args.hidden_dim))
    gat_heads = int(metadata.get("gat_heads", args.gat_heads))
    dropout = float(metadata.get("dropout", args.dropout_defense if defense == "dropout" else args.dropout))
    model = build_model(args.model, data.num_features, hidden_dim, data.num_classes, dropout, gat_heads).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def compute_losses(model, data, edge_index: torch.Tensor, train_mask: torch.Tensor, test_mask: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        logits = model(data.x.to(device), edge_index.to(device))
        losses = F.cross_entropy(logits, data.y.to(device), reduction="none").cpu().numpy()
    return losses[train_mask.numpy()], losses[test_mask.numpy()]


def loss_auc(member_losses: np.ndarray, nonmember_losses: np.ndarray) -> float:
    labels = np.concatenate([np.zeros_like(nonmember_losses), np.ones_like(member_losses)])
    scores = np.concatenate([-nonmember_losses, -member_losses])
    return float(roc_auc_score(labels, scores))


def normalized_hist(ax, values: np.ndarray, bins: np.ndarray, color: str, label: str) -> None:
    weights = np.ones_like(values, dtype=np.float64) / max(len(values), 1)
    ax.hist(values, bins=bins, weights=weights, alpha=0.55, color=color, label=label, edgecolor=color, linewidth=0.4)


def stat_box(ax, values: np.ndarray, color: str, name: str, xy: tuple[float, float]) -> None:
    text = f"E[l]_{name}={values.mean():.2f}\nVar[l]_{name}={values.var():.2f}"
    ax.text(
        xy[0], xy[1], text,
        transform=ax.transAxes,
        fontsize=9,
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "edgecolor": color, "alpha": 0.9, "linewidth": 0.8},
    )


def panel_title(index: int, defense: str, label_override: str | None, metadata: Dict[str, object]) -> str:
    prefix = f"({chr(ord('a') + index)})"
    if label_override:
        return f"{prefix} {label_override}"
    label = DEFENSE_LABELS.get(defense, defense)
    if defense == "relaxloss" and "relax_alpha" in metadata:
        return f"{prefix} {label} (alpha={metadata['relax_alpha']})"
    return f"{prefix} {label}"


def main() -> None:
    args = parse_args()
    results_path = os.path.join(args.run_dir, "results.csv")
    if not os.path.exists(results_path):
        raise FileNotFoundError(results_path)
    results = pd.read_csv(results_path)
    filtered = results[(results["sampling"] == args.sampling) & (results["model"] == args.model)]
    if filtered.empty:
        raise ValueError(f"No rows for sampling={args.sampling}, model={args.model} in {results_path}")

    seed = int(_get_run_value(filtered, "seed", 1000))
    train_ratio = float(_get_run_value(filtered, "train_ratio", 0.5))
    data = load_chameleon(args.data_root)
    _, _, train_mask, test_mask = build_split(data, args.sampling, train_ratio, seed)
    edge_eval = edge_index_for_regime(data.edge_index, train_mask, args.regime)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = args.alpha_labels or []
    fig, axes = plt.subplots(1, len(args.defenses), figsize=(4.6 * len(args.defenses), 4.1), squeeze=False)
    stats_rows = []

    for idx, defense in enumerate(args.defenses):
        ax = axes[0, idx]
        model_path = os.path.join(args.run_dir, "models", args.sampling, defense, f"{args.model}.pt")
        if not os.path.exists(model_path) and defense in {"no_defense", "none"}:
            model_path = os.path.join(args.run_dir, "models", args.sampling, "vanilla", f"{args.model}.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)
        state_dict, metadata = load_checkpoint(model_path)
        model = build_target_model(defense, data, state_dict, metadata, args, device)
        member_losses, nonmember_losses = compute_losses(model, data, edge_eval, train_mask, test_mask, device)
        auc = loss_auc(member_losses, nonmember_losses)

        all_losses = np.concatenate([member_losses, nonmember_losses])
        xmax = args.x_max if args.x_max is not None else float(np.quantile(all_losses, 0.995))
        xmax = max(xmax, 1e-6)
        bins = np.linspace(0.0, xmax, args.bins + 1)
        normalized_hist(ax, nonmember_losses, bins, "#1f77b4", "non-member")
        normalized_hist(ax, member_losses, bins, "#2ca02c", "member")
        ax.axvline(nonmember_losses.mean(), color="#1f77b4", linestyle="--", linewidth=0.8)
        ax.axvline(member_losses.mean(), color="#2ca02c", linestyle="--", linewidth=0.8)
        stat_box(ax, nonmember_losses, "#1f77b4", "non", (0.58, 0.74))
        stat_box(ax, member_losses, "#2ca02c", "mem", (0.58, 0.49))
        ax.set_title(panel_title(idx, defense, labels[idx] if idx < len(labels) else None, metadata), y=-0.28, fontsize=12)
        ax.set_xlabel("loss")
        if idx == 0:
            ax.set_ylabel("normalized frequency")
        ax.set_xlim(0.0, xmax)
        ax.legend(loc="upper right", fontsize=9)
        ax.text(0.03, 0.95, f"Loss AUC={auc:.3f}", transform=ax.transAxes, va="top", fontsize=9)
        stats_rows.append({
            "sampling": args.sampling,
            "model": args.model,
            "defense": defense,
            "regime": args.regime,
            "member_mean": float(member_losses.mean()),
            "member_var": float(member_losses.var()),
            "nonmember_mean": float(nonmember_losses.mean()),
            "nonmember_var": float(nonmember_losses.var()),
            "loss_auc": auc,
        })

    fig.suptitle(f"Loss histograms - Chameleon - {args.sampling} - {args.model} - {args.regime}", y=1.02)
    fig.tight_layout()
    output = args.output or os.path.join(args.run_dir, "plots", f"loss_hist_{args.sampling}_{args.model}_{args.regime}_{'_'.join(args.defenses)}.png")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    stats_path = os.path.splitext(output)[0] + ".csv"
    pd.DataFrame(stats_rows).to_csv(stats_path, index=False)
    print(output)
    print(stats_path)


if __name__ == "__main__":
    main()


