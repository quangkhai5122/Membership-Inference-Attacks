from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REGIME_ORDER = ["orig", "all_edges", "no_graph"]
DEFENSE_ORDER = [
    "no_defense",
    "vanilla",
    "relaxloss",
    "adaptive_relaxloss",
    "label_smoothing",
    "confidence_penalty",
    "dropout",
    "dropedge",
    "consistency_only",
    "geir",
    "geir_no_adaptive",
    "geir_no_invariance",
    "geir_clean_drop",
]
DEFENSE_LABELS = {
    "no_defense": "No defense",
    "vanilla": "No defense",
    "relaxloss": "RelaxLoss",
    "adaptive_relaxloss": "Adaptive RelaxLoss",
    "label_smoothing": "Label smoothing",
    "confidence_penalty": "Confidence penalty",
    "dropout": "Dropout",
    "dropedge": "DropEdge",
    "consistency_only": "Consistency only",
    "geir": "GEIR",
    "geir_no_adaptive": "GEIR fixed target",
    "geir_no_invariance": "GEIR no invariance",
    "geir_clean_drop": "GEIR clean+drop",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Chameleon MIA comparison across defenses.")
    parser.add_argument("--results", type=str, required=True, help="Path to results.csv from run_experiments.py")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--metric", type=str, default="attack_auc_mean")
    parser.add_argument("--ylabel", type=str, default=None)
    return parser.parse_args()


def ordered_index(values: pd.Index) -> list[str]:
    present = set(values)
    ordered = [name for name in DEFENSE_ORDER if name in present]
    ordered.extend(sorted(present.difference(ordered)))
    return ordered


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.results)
    if args.metric not in df.columns:
        raise ValueError(f"Metric not found in results.csv: {args.metric}")
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.results), "plots")
    os.makedirs(output_dir, exist_ok=True)

    for (sampling, model), group in df.groupby(["sampling", "model"]):
        pivot = group.pivot_table(index="defense", columns="regime", values=args.metric, aggfunc="mean")
        pivot = pivot.reindex(ordered_index(pivot.index))
        pivot = pivot[[col for col in REGIME_ORDER if col in pivot.columns]]
        pivot.index = [DEFENSE_LABELS.get(name, name) for name in pivot.index]
        ax = pivot.plot(kind="bar", figsize=(12, 5), width=0.8)
        if "auc" in args.metric:
            ax.set_ylim(0.0, 1.0)
            ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="random guess")
        ax.set_title(f"Chameleon {args.metric} - {model} - {sampling}")
        ax.set_xlabel("Defense")
        ax.set_ylabel(args.ylabel or args.metric)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="best")
        plt.tight_layout()
        path = os.path.join(output_dir, f"{args.metric}_{sampling}_{model}.png")
        plt.savefig(path, dpi=200)
        plt.close()
        print(path)


if __name__ == "__main__":
    main()
