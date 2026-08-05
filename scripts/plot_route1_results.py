from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _load(run_dir: Path, table: str) -> pd.DataFrame:
    path = run_dir / "tables" / f"{table}.csv.gz"
    return pd.read_csv(path, low_memory=False) if path.exists() else pd.DataFrame()


def _save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output / f"{name}.png", dpi=220)
    fig.savefig(output / f"{name}.pdf")
    plt.close(fig)


def plot_signed_lambda(trials: pd.DataFrame, output: Path) -> None:
    frame = trials[trials["experiment"] == "E1"]
    if frame.empty:
        return
    groups = [column for column in ("classifier_variant", "membership_unit") if column in frame]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for key, panel in frame.groupby(groups, dropna=False):
        label = "/".join(map(str, key if isinstance(key, tuple) else (key,)))
        summary = panel.groupby("lambda", as_index=False).agg(
            alignment=("classifier_alignment", "mean"),
            neighbor_gap=("neighbor_inference_membership_gap", "mean"),
            advantage=("attack_neighbor_composite_ks_advantage", "mean"),
        )
        axes[0].plot(summary["lambda"], summary["alignment"], marker="o", label=label)
        axes[1].plot(summary["lambda"], summary["neighbor_gap"], marker="o", label=label)
        axes[2].plot(summary["lambda"], summary["advantage"], marker="o", label=label)
    axes[0].set_ylabel(r"classifier alignment $\alpha_w$")
    axes[1].set_ylabel("member/nonmember neighbor-effect gap")
    axes[2].set_ylabel("composite threshold advantage")
    for ax in axes:
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(r"signed $\lambda$")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    _save(fig, output, "E1_signed_lambda")


def plot_decomposition(decomposition: pd.DataFrame, output: Path) -> None:
    if decomposition.empty:
        return
    columns = ["direct_exact_logistic_loss", "graph_exact_logistic_loss", "query_exact_logistic_loss"]
    summary = decomposition.groupby(["membership_unit", "aggregation"], dropna=False)[columns].mean().reset_index()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(summary))
    width = 0.24
    for index, column in enumerate(columns):
        ax.bar(x + (index - 1) * width, summary[column], width, label=column.removesuffix("_logistic_loss"))
    ax.set_xticks(x, [f"{row.membership_unit}/{row.aggregation}" for row in summary.itertuples()], rotation=25)
    ax.set_ylabel("mean exact loss-score component")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    _save(fig, output, "E4_exact_decomposition")


def plot_degree(trials: pd.DataFrame, output: Path) -> None:
    frame = trials[trials["experiment"] == "E5"]
    if frame.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for n, panel in frame.groupby("num_nodes"):
        panel = panel.groupby("avg_degree_target", as_index=False).mean(numeric_only=True)
        axes[0].plot(panel["avg_degree_target"], panel["H_error_mean"], marker="o", label=f"n={int(n)}")
        axes[1].plot(panel["avg_degree_target"], panel["Psi_scaled_error_max"], marker="o", label=f"n={int(n)}")
    axes[0].set_ylabel("mean |H-lambda|")
    axes[1].set_ylabel("max scaled Psi error")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("target degree")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    _save(fig, output, "E5_degree_concentration")


def plot_heterogeneity(trials: pd.DataFrame, output: Path) -> None:
    frame = trials[trials["experiment"] == "E6"]
    if frame.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for lambda_value, panel in frame.groupby("lambda"):
        summary = panel.groupby("rewire_strength", as_index=False).agg(
            var_Psi=("var_Psi", "mean"),
            risk=("nonmember_logistic_risk", "mean"),
            advantage=("attack_logistic_loss_ks_advantage", "mean"),
        ).sort_values("var_Psi")
        axes[0].plot(summary["var_Psi"], summary["risk"], marker="o", label=f"lambda={lambda_value:g}")
        axes[1].plot(summary["var_Psi"], summary["advantage"], marker="o", label=f"lambda={lambda_value:g}")
    axes[0].set_ylabel("nonmember logistic risk")
    axes[1].set_ylabel("loss threshold advantage")
    for ax in axes:
        ax.set_xlabel("Var(Psi)")
        ax.grid(alpha=0.25)
        ax.legend()
    _save(fig, output, "E6_heterogeneity")


def plot_profile_attacks(trials: pd.DataFrame, output: Path) -> None:
    frame = trials[trials["experiment"].isin(["E7", "E9"])]
    if frame.empty:
        return
    metrics = [
        "classifier_loss_only_ks_advantage",
        "classifier_struct_oracle_ks_advantage",
        "classifier_struct_practical_ks_advantage",
        "classifier_joint_oracle_loss_ks_advantage",
        "classifier_joint_practical_loss_ks_advantage",
    ]
    metrics = [column for column in metrics if column in frame]
    group = [column for column in ("experiment", "dataset", "sampler") if column in frame]
    summary = frame.groupby(group, dropna=False)[metrics].mean().reset_index()
    fig, ax = plt.subplots(figsize=(max(9, 1.2 * len(summary)), 4.8))
    x = np.arange(len(summary))
    width = 0.8 / max(len(metrics), 1)
    for index, metric in enumerate(metrics):
        ax.bar(x + (index - (len(metrics) - 1) / 2) * width, summary[metric], width, label=metric.replace("classifier_", "").replace("_ks_advantage", ""))
    labels = ["/".join(str(getattr(row, col)) for col in group) for row in summary.itertuples()]
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("held-out achieved advantage")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, output, "E7_E9_profile_attacks")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot all available Route-1 experiment panels.")
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def main() -> None:
    run_dir = Path(parse_args().run_dir)
    output = run_dir / "figures"
    output.mkdir(parents=True, exist_ok=True)
    trials = _load(run_dir, "trial_metrics")
    decomposition = _load(run_dir, "decomposition")
    if not trials.empty:
        plot_signed_lambda(trials, output)
        plot_degree(trials, output)
        plot_heterogeneity(trials, output)
        plot_profile_attacks(trials, output)
    plot_decomposition(decomposition, output)
    print(output)


if __name__ == "__main__":
    main()
