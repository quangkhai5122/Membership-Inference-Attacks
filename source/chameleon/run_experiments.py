from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import pandas as pd
import torch
import torch.nn.functional as F

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
if FILE_DIR not in sys.path:
    sys.path.append(FILE_DIR)

from attack import collect_attack_features, collect_exposure_attack_features, repeated_attack
from dataset import build_split, build_training_views, drop_edges, edge_index_for_regime, load_chameleon, set_seed
from losses import defense_loss, js_divergence_from_logits, mean_cross_entropy, mean_relax_loss
from models import build_model

REGIMES = ["orig", "all_edges", "no_graph"]
GEIR_DEFENSES = {"geir", "geir_no_adaptive", "geir_no_invariance", "geir_clean_drop"}
ADAPTIVE_DEFENSES = {"adaptive_relaxloss", "geir", "geir_no_invariance", "geir_clean_drop"}
MULTI_VIEW_DEFENSES = {"consistency_only", "geir", "geir_no_adaptive", "geir_no_invariance", "geir_clean_drop"}


def parse_csv_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def str2bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chameleon GNN MIA experiments with graph-aware defenses.")
    parser.add_argument("--data_root", type=str, default="data/chameleon/geom_gcn/raw")
    parser.add_argument("--output_dir", type=str, default="results/chameleon")
    parser.add_argument("--models", type=parse_csv_list, default=parse_csv_list("gcn,graphsage,gat"))
    parser.add_argument(
        "--defenses",
        type=parse_csv_list,
        default=parse_csv_list(
            "no_defense,relaxloss,adaptive_relaxloss,label_smoothing,confidence_penalty,"
            "dropout,dropedge,consistency_only,geir,geir_no_adaptive,geir_no_invariance,geir_clean_drop"
        ),
    )
    parser.add_argument("--samplings", type=parse_csv_list, default=parse_csv_list("random,snowball"))
    parser.add_argument("--train_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--dropout_defense", type=float, default=0.7)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--relax_alpha", type=float, default=0.5)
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
    return parser.parse_args()


def accuracy(logits: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    idx = mask.to(logits.device)
    if int(idx.sum().item()) == 0:
        return float("nan")
    preds = logits[idx].argmax(dim=1)
    return float((preds == labels.to(logits.device)[idx]).float().mean().item())


def _masked_logits(logits_by_view: dict[str, torch.Tensor], mask: torch.Tensor) -> dict[str, torch.Tensor]:
    return {name: logits[mask] for name, logits in logits_by_view.items()}


def _view_names_for_defense(defense: str) -> tuple[str, ...]:
    if defense == "geir_clean_drop":
        return ("clean", "drop")
    if defense in MULTI_VIEW_DEFENSES:
        return ("clean", "drop", "self")
    return ("clean",)


def _adaptive_target(alpha_ema: float | None, current_ce: float, decay: float) -> float:
    if alpha_ema is None:
        return current_ce
    return decay * alpha_ema + (1.0 - decay) * current_ce


def train_target_model(
    model_name: str,
    defense: str,
    data,
    train_mask: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.nn.Module, Dict[str, float]]:
    defense = defense.lower()
    dropout = args.dropout_defense if defense == "dropout" else args.dropout
    model = build_model(model_name, data.num_features, args.hidden_dim, data.num_classes, dropout, args.gat_heads).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    x = data.x.to(device)
    y = data.y.to(device)
    edge_train = edge_index_for_regime(data.edge_index, train_mask, "train")
    train_mask_device = train_mask.to(device)
    y_train = y[train_mask_device]
    uses_adaptive_target = defense in ADAPTIVE_DEFENSES
    alpha_ema: float | None = None
    alpha_hat: float | None = None
    relax_active_epochs = 0
    js_values: list[float] = []

    for epoch in range(args.epochs):
        model.train()
        view_names = _view_names_for_defense(defense)
        if defense == "dropedge":
            edge_views = {
                "drop": drop_edges(edge_train, args.geir_edge_drop_rate, args.seed + epoch),
            }
        elif len(view_names) > 1:
            all_views = build_training_views(
                edge_train,
                drop_rate=args.geir_edge_drop_rate,
                seed=args.seed + epoch,
                include_self_view="self" in view_names,
            )
            edge_views = {name: all_views[name] for name in view_names}
        else:
            edge_views = {"clean": edge_train}

        logits_by_view = {name: model(x, edge.to(device)) for name, edge in edge_views.items()}
        clean_logits = logits_by_view.get("clean", next(iter(logits_by_view.values())))
        clean_ce = F.cross_entropy(clean_logits[train_mask_device], y_train)

        if uses_adaptive_target and epoch < args.geir_warmup_epochs:
            alpha_ema = _adaptive_target(alpha_ema, float(clean_ce.item()), args.geir_alpha_ema_decay)
            loss = mean_cross_entropy(_masked_logits(logits_by_view, train_mask_device), y_train)
            if epoch == args.geir_warmup_epochs - 1:
                alpha_hat = alpha_ema
        else:
            if uses_adaptive_target and alpha_hat is None:
                alpha_hat = alpha_ema if alpha_ema is not None else float(clean_ce.item())
            relax_epoch = max(0, epoch - args.geir_warmup_epochs)
            masked_logits = _masked_logits(logits_by_view, train_mask_device)
            if defense == "dropedge":
                loss = F.cross_entropy(masked_logits["drop"], y_train)
            elif defense == "adaptive_relaxloss":
                loss = mean_relax_loss(
                    masked_logits,
                    y_train,
                    epoch=relax_epoch,
                    alpha=float(alpha_hat),
                    upper=args.relax_upper,
                    flatten_only_wrong=args.relax_flatten_only_wrong,
                )
            elif defense == "consistency_only":
                js_loss = js_divergence_from_logits(masked_logits)
                js_values.append(float(js_loss.item()))
                loss = mean_cross_entropy(masked_logits, y_train) + args.geir_consistency_weight * js_loss
            elif defense in GEIR_DEFENSES:
                target_alpha = args.relax_alpha if defense == "geir_no_adaptive" else float(alpha_hat)
                relax_term = mean_relax_loss(
                    masked_logits,
                    y_train,
                    epoch=relax_epoch,
                    alpha=target_alpha,
                    upper=args.relax_upper,
                    flatten_only_wrong=args.relax_flatten_only_wrong,
                )
                if defense == "geir_no_invariance":
                    loss = relax_term
                else:
                    js_loss = js_divergence_from_logits(masked_logits)
                    js_values.append(float(js_loss.item()))
                    loss = relax_term + args.geir_consistency_weight * js_loss
            else:
                loss = defense_loss(clean_logits[train_mask_device], y_train, defense, epoch, args)

            target_alpha = None
            if defense == "relaxloss":
                target_alpha = args.relax_alpha
            elif defense in ADAPTIVE_DEFENSES:
                target_alpha = alpha_hat
            elif defense == "geir_no_adaptive":
                target_alpha = args.relax_alpha
            if target_alpha is not None and float(clean_ce.item()) <= float(target_alpha):
                relax_active_epochs += 1

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if uses_adaptive_target and alpha_hat is None:
        alpha_hat = alpha_ema
    diagnostics = {
        "adaptive_alpha_hat": float(alpha_hat) if alpha_hat is not None else float("nan"),
        "relax_active_epochs": float(relax_active_epochs),
        "geir_train_js_mean": float(sum(js_values) / len(js_values)) if js_values else float("nan"),
    }
    return model, diagnostics


def _prefix_metrics(metrics: Dict[str, float], prefix: str) -> Dict[str, float]:
    return {f"{prefix}{key}": value for key, value in metrics.items()}


def evaluate_regime(
    model: torch.nn.Module,
    data,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    regime: str,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, float]:
    edge_eval = edge_index_for_regime(data.edge_index, train_mask, regime)
    model.eval()
    with torch.no_grad():
        logits = model(data.x.to(device), edge_eval.to(device))
        losses = F.cross_entropy(logits, data.y.to(device), reduction="none")
    train_acc = accuracy(logits, data.y, train_mask)
    test_acc = accuracy(logits, data.y, test_mask)
    perf_gap = (train_acc - test_acc) / max(train_acc, 1e-12) * 100.0
    train_mask_device = train_mask.to(device)
    test_mask_device = test_mask.to(device)
    member_loss_mean = float(losses[train_mask_device].mean().item())
    nonmember_loss_mean = float(losses[test_mask_device].mean().item())
    loss_gap = nonmember_loss_mean - member_loss_mean
    attack_x, membership, _ = collect_attack_features(model, data.x, data.y, edge_eval, train_mask, test_mask, device)
    attack_stats = repeated_attack(
        attack_x,
        membership,
        seed=args.seed,
        repeats=args.attack_repeats,
        known_ratio=args.attack_known_ratio,
        epochs=args.attack_epochs,
        lr=args.attack_lr,
        hidden_dim=args.attack_hidden_dim,
        device=device,
    )

    exposure_stats: Dict[str, float] = {
        "exposure_attack_auc_mean": float("nan"),
        "exposure_attack_auc_std": float("nan"),
        "exposure_attack_adv_mean": float("nan"),
        "exposure_attack_adv_std": float("nan"),
        "exposure_attack_acc_mean": float("nan"),
        "exposure_attack_acc_std": float("nan"),
        "posterior_js_clean_drop_mean": float("nan"),
        "posterior_js_clean_self_mean": float("nan"),
        "posterior_js_drop_self_mean": float("nan"),
    }
    if args.include_exposure_attack:
        edge_views = {
            "clean": edge_eval,
            "drop": drop_edges(edge_eval, args.attack_edge_drop_rate, args.seed + 1000 + REGIMES.index(regime)),
            "self": torch.empty((2, 0), dtype=torch.long),
        }
        exposure_x, exposure_membership, _, drift_metrics = collect_exposure_attack_features(
            model,
            data.x,
            data.y,
            edge_views,
            train_mask,
            test_mask,
            device,
        )
        raw_exposure_stats = repeated_attack(
            exposure_x,
            exposure_membership,
            seed=args.seed,
            repeats=args.attack_repeats,
            known_ratio=args.attack_known_ratio,
            epochs=args.attack_epochs,
            lr=args.attack_lr,
            hidden_dim=args.attack_hidden_dim,
            device=device,
        )
        exposure_stats.update(_prefix_metrics(raw_exposure_stats, "exposure_"))
        exposure_stats.update(drift_metrics)
    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "perf_gap_pct": perf_gap,
        "member_loss_mean": member_loss_mean,
        "nonmember_loss_mean": nonmember_loss_mean,
        "loss_gap": loss_gap,
        **attack_stats,
        **exposure_stats,
    }


def save_model(model: torch.nn.Module, path: str, metadata: Dict[str, object]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "metadata": metadata}, path)


def model_metadata(model_name: str, defense: str, args: argparse.Namespace, diagnostics: Dict[str, float]) -> Dict[str, object]:
    dropout = args.dropout_defense if defense.lower() == "dropout" else args.dropout
    return {
        "sampling": None,
        "defense": defense,
        "model": model_name,
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "hidden_dim": args.hidden_dim,
        "dropout": dropout,
        "dropout_defense": args.dropout_defense,
        "gat_heads": args.gat_heads,
        "relax_alpha": args.relax_alpha,
        "relax_upper": args.relax_upper,
        "relax_flatten_only_wrong": args.relax_flatten_only_wrong,
        "label_smoothing": args.label_smoothing,
        "confidence_penalty": args.confidence_penalty,
        "geir_warmup_epochs": args.geir_warmup_epochs,
        "geir_alpha_ema_decay": args.geir_alpha_ema_decay,
        "geir_consistency_weight": args.geir_consistency_weight,
        "geir_edge_drop_rate": args.geir_edge_drop_rate,
        **diagnostics,
    }


def result_fieldnames() -> list[str]:
    return [
        "dataset",
        "seed",
        "train_ratio",
        "sampling",
        "model",
        "defense",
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


def write_rows(path: str, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary(rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    group_cols = ["dataset", "seed", "train_ratio", "sampling", "model", "defense"]
    if "relax_alpha" in df.columns:
        group_cols.append("relax_alpha")
    summary_rows = []
    for keys, group in df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        row.update(
            {
                "edge_homophily": group["edge_homophily"].iloc[0],
                "adaptive_alpha_hat": group["adaptive_alpha_hat"].iloc[0],
                "relax_active_epochs": group["relax_active_epochs"].iloc[0],
                "geir_train_js_mean": group["geir_train_js_mean"].iloc[0],
                "mean_test_acc": group["test_acc"].mean(),
                "worst_case_attack_adv_mean": group["attack_adv_mean"].max(),
                "regime_sensitivity_attack_adv_mean": group["attack_adv_mean"].max() - group["attack_adv_mean"].min(),
                "worst_case_exposure_attack_adv_mean": group["exposure_attack_adv_mean"].max(),
                "regime_sensitivity_exposure_attack_adv_mean": group["exposure_attack_adv_mean"].max() - group["exposure_attack_adv_mean"].min(),
                "mean_posterior_js_clean_drop": group["posterior_js_clean_drop_mean"].mean(),
                "mean_posterior_js_clean_self": group["posterior_js_clean_self_mean"].mean(),
                "mean_posterior_js_drop_self": group["posterior_js_drop_self_mean"].mean(),
            }
        )
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def edge_homophily(data) -> float:
    src, dst = data.edge_index
    return float((data.y[src] == data.y[dst]).float().mean().item())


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
    print(f"Writing results to {results_path}")
    homophily = edge_homophily(data)
    print(f"Edge homophily: {homophily:.4f}")
    rows: List[Dict[str, object]] = []
    for sampling in args.samplings:
        train_idx, test_idx, train_mask, test_mask = build_split(data, sampling, args.train_ratio, args.seed)
        print(f"Split {sampling}: train={len(train_idx)}, test={len(test_idx)}")
        for model_name in args.models:
            for defense in args.defenses:
                set_seed(args.seed)
                print(f"Training model={model_name} defense={defense} sampling={sampling}")
                model, diagnostics = train_target_model(model_name, defense, data, train_mask, args, device)
                if args.save_models:
                    metadata = model_metadata(model_name, defense, args, diagnostics)
                    metadata["sampling"] = sampling
                    save_model(model, os.path.join(output_dir, "models", sampling, defense, f"{model_name}.pt"), metadata)
                for regime in REGIMES:
                    stats = evaluate_regime(model, data, train_mask, test_mask, regime, args, device)
                    row = {
                        "dataset": "Chameleon",
                        "seed": args.seed,
                        "train_ratio": args.train_ratio,
                        "sampling": sampling,
                        "model": model_name,
                        "defense": defense,
                        "regime": regime,
                        "edge_homophily": homophily,
                        **diagnostics,
                        **stats,
                    }
                    rows.append(row)
                    print(
                        f"  {regime}: test_acc={stats['test_acc']:.4f}, "
                        f"auc={stats['attack_auc_mean']:.4f}, adv={stats['attack_adv_mean']:.4f}, "
                        f"exposure_adv={stats['exposure_attack_adv_mean']:.4f}"
                    )
                    write_rows(results_path, result_fieldnames(), rows)
                    build_summary(rows).to_csv(summary_path, index=False)
    print(f"Done. Results: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()





