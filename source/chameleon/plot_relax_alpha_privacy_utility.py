from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REGIME_ORDER = ["orig", "all_edges", "no_graph"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot RelaxLoss alpha privacy-utility panels for Chameleon sweeps.")
    parser.add_argument("--results", type=str, required=True, help="results.csv from run_relax_alpha_sweep.py")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--accuracy_percent", action="store_true", default=True)
    return parser.parse_args()


def ordered(values, preferred):
    present = list(dict.fromkeys(values))
    result = [item for item in preferred if item in present]
    result.extend(sorted([item for item in present if item not in result]))
    return result


def plot_group(group: pd.DataFrame, sampling: str, model: str, output_dir: str, accuracy_percent: bool) -> str:
    regimes = ordered(group["regime"].unique(), REGIME_ORDER)
    fig, axes = plt.subplots(1, len(regimes), figsize=(5 * len(regimes), 4), sharey=True)
    if len(regimes) == 1:
        axes = [axes]
    y_scale = 100.0 if accuracy_percent else 1.0
    y_label = "Test Accuracy (%)" if accuracy_percent else "Test Accuracy"
    legend_handles = []
    legend_labels = []

    for ax, regime in zip(axes, regimes):
        panel = group[group["regime"] == regime]
        relax = panel[panel["defense"] == "relaxloss"].dropna(subset=["relax_alpha"]).sort_values("relax_alpha")
        baseline = panel[panel["defense"].isin(["no_defense", "vanilla", "none"])]
        max_y = panel["test_acc"].max() * y_scale
        ideal = ax.scatter([0.5], [max_y], marker="X", s=120, color="#f08080", label="Ideal defense", zorder=4)
        if not baseline.empty:
            row = baseline.iloc[0]
            base = ax.scatter(
                [row["attack_auc_mean"]],
                [row["test_acc"] * y_scale],
                marker="X",
                s=95,
                color="#17becf",
                label="No defense",
                zorder=4,
            )
        else:
            base = None
        if not relax.empty:
            line = ax.plot(
                relax["attack_auc_mean"].to_numpy(),
                relax["test_acc"].to_numpy() * y_scale,
                color="#1f77b4",
                linewidth=1.2,
                alpha=0.85,
                label="RelaxLoss alpha sweep",
            )[0]
            points = ax.scatter(
                relax["attack_auc_mean"],
                relax["test_acc"] * y_scale,
                marker="^",
                s=80,
                color="#1f77b4",
                zorder=3,
            )
            for _, row in relax.iterrows():
                ax.annotate(
                    f"{row['relax_alpha']:g}",
                    (row["attack_auc_mean"], row["test_acc"] * y_scale),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                )
        else:
            line = None
        ax.set_title(regime)
        ax.set_xlabel("Attack AUC")
        ax.set_xlim(0.45, 1.0)
        ax.grid(alpha=0.3)
        if not legend_handles:
            legend_handles.append(ideal)
            legend_labels.append("Ideal defense")
            if base is not None:
                legend_handles.append(base)
                legend_labels.append("No defense")
            if line is not None:
                legend_handles.append(line)
                legend_labels.append("RelaxLoss alpha sweep")
    axes[0].set_ylabel(y_label)
    fig.suptitle(f"RelaxLoss Alpha Sweep - Chameleon - {sampling} - {model}")
    fig.legend(legend_handles, legend_labels, loc="lower center", ncol=len(legend_labels), frameon=True)
    fig.tight_layout(rect=(0, 0.13, 1, 0.93))
    path = os.path.join(output_dir, f"relax_alpha_privacy_utility_{sampling}_{model}.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.results)
    if "relax_alpha" not in df.columns:
        raise ValueError("results.csv must contain a relax_alpha column from run_relax_alpha_sweep.py")
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.results), "plots")
    os.makedirs(output_dir, exist_ok=True)
    for (sampling, model), group in df.groupby(["sampling", "model"]):
        print(plot_group(group, sampling, model, output_dir, args.accuracy_percent))


if __name__ == "__main__":
    main()

