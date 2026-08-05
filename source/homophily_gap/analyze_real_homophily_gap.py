from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Callable

import pandas as pd
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from source.chameleon.dataset import build_split as build_chameleon_split
from source.chameleon.dataset import edge_index_for_regime as chameleon_edges_for_regime
from source.chameleon.dataset import load_chameleon
from source.cora.dataset import build_split as build_cora_split
from source.cora.dataset import edge_index_for_regime as cora_edges_for_regime
from source.cora.dataset import load_cora


REGIMES = ("orig", "all_edges", "no_graph")


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure membership-conditioned homophily gap on real datasets.")
    parser.add_argument("--datasets", type=parse_csv_list, default=parse_csv_list("cora,chameleon"))
    parser.add_argument("--samplings", type=parse_csv_list, default=parse_csv_list("random,snowball"))
    parser.add_argument("--train_ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--cora_root", type=str, default="data/cora")
    parser.add_argument("--chameleon_root", type=str, default="data/chameleon/geom_gcn/raw")
    parser.add_argument("--cora_results", type=str, default=None)
    parser.add_argument("--chameleon_results", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="results/homophily_gap_real")
    return parser.parse_args()


def _stats(edge_index: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    if edge_index.numel() == 0:
        return {"local_homophily": 0.0, "rho": 0.0, "avg_degree": 0.0}
    src, dst = edge_index
    degrees = torch.bincount(src, minlength=labels.numel()).float()
    same = (labels[src] == labels[dst]).float()
    same_counts = torch.bincount(src, weights=same, minlength=labels.numel())
    valid = mask & (degrees > 0)
    if not bool(valid.any()):
        return {"local_homophily": 0.0, "rho": 0.0, "avg_degree": 0.0}
    local_h = same_counts[valid] / degrees[valid]
    rho = 2.0 * local_h - 1.0
    return {
        "local_homophily": float(local_h.mean().item()),
        "rho": float(rho.mean().item()),
        "avg_degree": float(degrees[valid].mean().item()),
    }


def _edge_homophily(edge_index: torch.Tensor, labels: torch.Tensor) -> float:
    if edge_index.numel() == 0:
        return 0.0
    src, dst = edge_index
    keep = src < dst
    if not bool(keep.any()):
        return 0.0
    return float((labels[src[keep]] == labels[dst[keep]]).float().mean().item())


def _dataset_rows(
    dataset_name: str,
    data,
    build_split: Callable,
    edge_builder: Callable,
    samplings: list[str],
    train_ratio: float,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sampling in samplings:
        _, _, train_mask, test_mask = build_split(data, sampling, train_ratio, seed)
        for regime in REGIMES:
            edge_eval = edge_builder(data.edge_index, train_mask, regime)
            member = _stats(edge_eval, data.y, train_mask)
            nonmember = _stats(edge_eval, data.y, test_mask)
            psi_member = member["avg_degree"] ** 0.5 * abs(member["rho"])
            psi_nonmember = nonmember["avg_degree"] ** 0.5 * abs(nonmember["rho"])
            rows.append(
                {
                    "dataset": dataset_name,
                    "seed": seed,
                    "train_ratio": train_ratio,
                    "sampling": sampling,
                    "regime": regime,
                    "edge_homophily": _edge_homophily(edge_eval, data.y),
                    "member_local_homophily": member["local_homophily"],
                    "nonmember_local_homophily": nonmember["local_homophily"],
                    "member_rho": member["rho"],
                    "nonmember_rho": nonmember["rho"],
                    "rho_gap": member["rho"] - nonmember["rho"],
                    "member_avg_degree": member["avg_degree"],
                    "nonmember_avg_degree": nonmember["avg_degree"],
                    "psi_member": psi_member,
                    "psi_nonmember": psi_nonmember,
                    "psi_gap": psi_member - psi_nonmember,
                }
            )
    return rows


def _write_rows(path: str, rows: list[dict[str, object]]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_optional_results(path: str | None) -> pd.DataFrame | None:
    if path is None:
        return None
    return pd.read_csv(path)


def _merge_geometry_with_results(geometry: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    keys = ["dataset", "seed", "train_ratio", "sampling", "regime"]
    return results.merge(geometry, on=keys, how="left", suffixes=("", "_geometry"))


def _correlations(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [metric for metric in ["loss_gap", "attack_adv_mean", "exposure_attack_adv_mean"] if metric in merged.columns]
    for dataset, group in merged.groupby("dataset", dropna=False):
        for target in metrics:
            if group[target].notna().sum() < 2:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "metric": target,
                    "corr_rho_gap": group[["rho_gap", target]].corr().iloc[0, 1],
                    "corr_psi_gap": group[["psi_gap", target]].corr().iloc[0, 1],
                    "corr_edge_homophily": group[["edge_homophily_geometry", target]].corr().iloc[0, 1]
                    if "edge_homophily_geometry" in group.columns
                    else group[["edge_homophily", target]].corr().iloc[0, 1],
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []
    if "cora" in args.datasets:
        rows.extend(
            _dataset_rows(
                "Cora",
                load_cora(args.cora_root),
                build_cora_split,
                cora_edges_for_regime,
                args.samplings,
                args.train_ratio,
                args.seed,
            )
        )
    if "chameleon" in args.datasets:
        rows.extend(
            _dataset_rows(
                "Chameleon",
                load_chameleon(args.chameleon_root),
                build_chameleon_split,
                chameleon_edges_for_regime,
                args.samplings,
                args.train_ratio,
                args.seed,
            )
        )

    run_dir = os.path.join(args.output_dir, time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    geometry_path = os.path.join(run_dir, "geometry.csv")
    _write_rows(geometry_path, rows)
    print(geometry_path)

    frames = [frame for frame in [_load_optional_results(args.cora_results), _load_optional_results(args.chameleon_results)] if frame is not None]
    if frames:
        geometry = pd.DataFrame(rows)
        merged = _merge_geometry_with_results(geometry, pd.concat(frames, ignore_index=True))
        merged_path = os.path.join(run_dir, "merged_metrics.csv")
        merged.to_csv(merged_path, index=False)
        print(merged_path)
        correlations = _correlations(merged)
        if not correlations.empty:
            corr_path = os.path.join(run_dir, "correlations.csv")
            correlations.to_csv(corr_path, index=False)
            print(corr_path)


if __name__ == "__main__":
    main()
