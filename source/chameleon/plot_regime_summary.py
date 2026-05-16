from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import DEFENSE_LABELS, DEFENSE_ORDER


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot worst-case advantage and regime sensitivity from summary.csv.")
    parser.add_argument("--summary", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--prefix", type=str, default="attack")
    return parser.parse_args()


def ordered(values) -> list[str]:
    present = list(dict.fromkeys(values))
    result = [item for item in DEFENSE_ORDER if item in present]
    result.extend(sorted([item for item in present if item not in result]))
    return result


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.summary)
    worst_col = f"worst_case_{args.prefix}_adv_mean"
    sensitivity_col = f"regime_sensitivity_{args.prefix}_adv_mean"
    if worst_col not in df.columns or sensitivity_col not in df.columns:
        raise ValueError(f"Missing summary columns for prefix={args.prefix}")
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.summary), "plots")
    os.makedirs(output_dir, exist_ok=True)

    for (sampling, model), group in df.groupby(["sampling", "model"]):
        panel = group.copy()
        panel["defense"] = pd.Categorical(panel["defense"], categories=ordered(panel["defense"]), ordered=True)
        panel = panel.sort_values("defense")
        labels = [DEFENSE_LABELS.get(name, name) for name in panel["defense"].astype(str)]
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        axes[0].bar(labels, panel[worst_col])
        axes[0].set_title("Worst-case MA")
        axes[0].set_ylabel("Membership Advantage")
        axes[1].bar(labels, panel[sensitivity_col])
        axes[1].set_title("Regime sensitivity")
        axes[1].set_ylabel("MA range across regimes")
        for ax in axes:
            ax.tick_params(axis="x", rotation=35)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"Chameleon regime summary - {sampling} - {model} - {args.prefix}")
        fig.tight_layout()
        path = os.path.join(output_dir, f"regime_summary_{args.prefix}_{sampling}_{model}.png")
        fig.savefig(path, dpi=220)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
