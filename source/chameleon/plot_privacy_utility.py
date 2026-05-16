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
COLORS = {
    "no_defense": "#17becf",
    "vanilla": "#17becf",
    "relaxloss": "#1f77b4",
    "adaptive_relaxloss": "#4c78a8",
    "label_smoothing": "#d62728",
    "confidence_penalty": "#ff7f0e",
    "dropout": "#9467bd",
    "dropedge": "#8c564b",
    "consistency_only": "#7f7f7f",
    "geir": "#2ca02c",
    "geir_no_adaptive": "#bcbd22",
    "geir_no_invariance": "#e377c2",
    "geir_clean_drop": "#17a589",
}
MARKERS = {
    "no_defense": "X",
    "vanilla": "X",
    "geir": "o",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Figure-3-style privacy-utility curves for Chameleon results.")
    parser.add_argument("--results", type=str, nargs="+", required=True, help="One or more results.csv files.")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--x_metric", type=str, default="attack_auc_mean")
    parser.add_argument("--y_metric", type=str, default="test_acc")
    parser.add_argument("--accuracy_percent", action="store_true", default=True)
    return parser.parse_args()


def load_results(paths: list[str]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        frame["source_file"] = path
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df["defense"] = df["defense"].replace({"vanilla": "no_defense", "none": "no_defense"})
    return df


def ordered(values, preferred):
    present = list(dict.fromkeys(values))
    result = [item for item in preferred if item in present]
    result.extend(sorted([item for item in present if item not in result]))
    return result


def plot_group(group: pd.DataFrame, sampling: str, model: str, output_dir: str, x_metric: str, y_metric: str, accuracy_percent: bool) -> str:
    regimes = ordered(group["regime"].unique(), REGIME_ORDER)
    fig, axes = plt.subplots(1, len(regimes), figsize=(5 * len(regimes), 4), sharey=True)
    if len(regimes) == 1:
        axes = [axes]

    y_scale = 100.0 if accuracy_percent else 1.0
    y_label = "Test Accuracy (%)" if accuracy_percent else "Test Accuracy"
    handles = []
    labels = []

    for ax, regime in zip(axes, regimes):
        panel = group[group["regime"] == regime]
        max_y = panel[y_metric].max() * y_scale
        ax.scatter([0.5], [max_y], marker="X", s=120, color="#f08080", label="Ideal defense", zorder=4)
        for defense in ordered(panel["defense"].unique(), DEFENSE_ORDER):
            rows = panel[panel["defense"] == defense].sort_values(x_metric)
            color = COLORS.get(defense)
            marker = MARKERS.get(defense, "^")
            label = DEFENSE_LABELS.get(defense, defense)
            xs = rows[x_metric].to_numpy()
            ys = rows[y_metric].to_numpy() * y_scale
            if len(rows) > 1 and defense != "no_defense":
                ax.plot(xs, ys, color=color, linewidth=1.1, alpha=0.8)
            size = 95 if defense in {"no_defense", "geir"} else 70
            sc = ax.scatter(xs, ys, marker=marker, s=size, color=color, label=label, zorder=3)
            if label not in labels:
                handles.append(sc)
                labels.append(label)
        ax.set_title(regime)
        ax.set_xlabel(x_metric)
        if "auc" in x_metric:
            ax.set_xlim(0.45, 1.0)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(y_label)
    fig.suptitle(f"Chameleon Privacy-Utility - {sampling} - {model}")
    ideal_handle = axes[0].collections[0]
    handles = [ideal_handle] + handles
    labels = ["Ideal defense"] + labels
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6), frameon=True)
    fig.tight_layout(rect=(0, 0.16, 1, 0.93))
    path = os.path.join(output_dir, f"privacy_utility_{sampling}_{model}_{x_metric}.png")
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    df = load_results(args.results)
    if args.x_metric not in df.columns or args.y_metric not in df.columns:
        raise ValueError("Requested x/y metric is not present in the results files.")
    output_dir = args.output_dir or os.path.join(os.path.dirname(args.results[0]), "plots")
    os.makedirs(output_dir, exist_ok=True)
    for (sampling, model), group in df.groupby(["sampling", "model"]):
        path = plot_group(group, sampling, model, output_dir, args.x_metric, args.y_metric, args.accuracy_percent)
        print(path)


if __name__ == "__main__":
    main()
