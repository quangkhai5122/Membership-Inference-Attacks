from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot synthetic homophily-gap theorem-chain results.")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def _scatter_panel(ax, df: pd.DataFrame, x: str, y: str, title: str) -> None:
    for regime, group in df.groupby("regime"):
        ax.scatter(group[x], group[y], label=regime, alpha=0.65, s=20)
    corr = df[[x, y]].corr().iloc[0, 1]
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{title} (r={corr:.3f})")
    ax.grid(alpha=0.3)


def plot_chain(df: pd.DataFrame, output_dir: str) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    _scatter_panel(axes[0], df, "psi_gap", "margin_gap", "psi gap vs margin gap")
    _scatter_panel(axes[1], df, "psi_gap", "loss_gap", "psi gap vs loss gap")
    _scatter_panel(axes[2], df, "psi_gap", "attack_adv", "psi gap vs attack advantage")
    axes[0].legend(loc="best")
    fig.tight_layout()
    path = os.path.join(output_dir, "synthetic_chain.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_proxy(df: pd.DataFrame, output_dir: str) -> str:
    fig, ax = plt.subplots(figsize=(6, 5))
    _scatter_panel(ax, df, "theory_proxy_attack_adv", "attack_adv", "proxy vs empirical advantage")
    ax.legend(loc="best")
    fig.tight_layout()
    path = os.path.join(output_dir, "synthetic_proxy_vs_empirical.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_fixed_global_homophily(df: pd.DataFrame, output_dir: str) -> str:
    random_df = df[df["sampling"] == "random"].copy()
    values = sorted(random_df["global_homophily_target"].unique())
    fig, axes = plt.subplots(1, len(values), figsize=(5 * len(values), 4.6), sharey=True)
    if len(values) == 1:
        axes = [axes]
    for ax, homophily in zip(axes, values):
        panel = random_df[random_df["global_homophily_target"] == homophily]
        _scatter_panel(ax, panel, "psi_gap", "attack_adv", f"global h={homophily:g}")
    axes[0].legend(loc="best")
    fig.tight_layout()
    path = os.path.join(output_dir, "synthetic_same_global_homophily.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_regime_shift(df: pd.DataFrame, output_dir: str) -> str:
    random_df = df[df["sampling"] == "random"].copy()
    selection = random_df.sort_values(["rho_gap_target", "feature_signal", "avg_degree_target"]).tail(1)
    chosen = selection.iloc[0]
    mask = (
        (random_df["seed"] == chosen["seed"])
        & (random_df["global_homophily_target"] == chosen["global_homophily_target"])
        & (random_df["rho_gap_target"] == chosen["rho_gap_target"])
        & (random_df["feature_signal"] == chosen["feature_signal"])
        & (random_df["avg_degree_target"] == chosen["avg_degree_target"])
    )
    panel = random_df[mask].set_index("regime").loc[["orig", "all_edges", "no_graph"]].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    axes[0].bar(panel["regime"], panel["psi_gap"])
    axes[0].set_title("Regime shift in psi gap")
    axes[0].set_ylabel("psi_gap")
    axes[1].bar(panel["regime"], panel["attack_adv"])
    axes[1].set_title("Regime shift in attack advantage")
    axes[1].set_ylabel("attack_adv")
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"seed={int(chosen['seed'])}, h={chosen['global_homophily_target']:g}, "
        f"gap={chosen['rho_gap_target']:g}, d={chosen['avg_degree_target']:g}, "
        f"signal={chosen['feature_signal']:g}"
    )
    fig.tight_layout()
    path = os.path.join(output_dir, "synthetic_regime_shift.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.results)
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.results), "plots")
    os.makedirs(output_dir, exist_ok=True)
    for path in [
        plot_chain(df, output_dir),
        plot_proxy(df, output_dir),
        plot_fixed_global_homophily(df, output_dir),
        plot_regime_shift(df, output_dir),
    ]:
        print(path)


if __name__ == "__main__":
    main()

