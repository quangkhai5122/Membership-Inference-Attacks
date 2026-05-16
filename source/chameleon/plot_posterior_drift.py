from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from plot_results import DEFENSE_LABELS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot posterior drift against MI risk.")
    parser.add_argument("--results", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--x_metric", type=str, default="posterior_js_clean_self_mean")
    parser.add_argument("--y_metric", type=str, default="attack_adv_mean")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.results)
    if args.x_metric not in df.columns or args.y_metric not in df.columns:
        raise ValueError("Requested x/y metric is not present in results.csv")
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.results), "plots")
    os.makedirs(output_dir, exist_ok=True)

    for (sampling, model), group in df.groupby(["sampling", "model"]):
        fig, ax = plt.subplots(figsize=(7, 5))
        for defense, panel in group.groupby("defense"):
            ax.scatter(panel[args.x_metric], panel[args.y_metric], label=DEFENSE_LABELS.get(defense, defense), s=55)
        corr = group[[args.x_metric, args.y_metric]].corr().iloc[0, 1]
        ax.set_title(f"Chameleon posterior drift vs MI risk - {sampling} - {model} (r={corr:.3f})")
        ax.set_xlabel(args.x_metric)
        ax.set_ylabel(args.y_metric)
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        path = os.path.join(output_dir, f"posterior_drift_{sampling}_{model}_{args.y_metric}.png")
        fig.savefig(path, dpi=220)
        plt.close(fig)
        print(path)


if __name__ == "__main__":
    main()
