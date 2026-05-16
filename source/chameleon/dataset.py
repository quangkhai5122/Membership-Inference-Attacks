from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class ChameleonData:
    x: torch.Tensor
    y: torch.Tensor
    edge_index: torch.Tensor
    node_ids: List[str]
    label_names: List[str]
    id_to_idx: Dict[str, int]
    neighbors: List[List[int]]

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    @property
    def num_features(self) -> int:
        return self.x.size(1)

    @property
    def num_classes(self) -> int:
        return len(self.label_names)


def _row_normalize(features: np.ndarray) -> np.ndarray:
    rowsum = features.sum(axis=1, keepdims=True)
    rowsum[rowsum == 0.0] = 1.0
    return features / rowsum


def load_chameleon(root: str = "data/chameleon/geom_gcn/raw") -> ChameleonData:
    node_path = os.path.join(root, "out1_node_feature_label.txt")
    edge_path = os.path.join(root, "out1_graph_edges.txt")
    if not os.path.exists(node_path):
        raise FileNotFoundError(f"Missing {node_path}")
    if not os.path.exists(edge_path):
        raise FileNotFoundError(f"Missing {edge_path}")

    nodes = pd.read_csv(node_path, sep="\t", dtype={"node_id": str})
    node_ids = nodes["node_id"].astype(str).tolist()
    id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}

    features = np.stack(
        [np.fromstring(value, sep=",", dtype=np.float32) for value in nodes["feature"].astype(str)],
        axis=0,
    )
    features = _row_normalize(features)

    raw_labels = nodes["label"].astype(str).values
    label_names = sorted(pd.unique(raw_labels).tolist(), key=lambda value: int(value))
    label_to_idx = {label: idx for idx, label in enumerate(label_names)}
    labels = np.array([label_to_idx[label] for label in raw_labels], dtype=np.int64)

    raw_edges = pd.read_csv(edge_path, sep="\t", dtype=str)
    edges = set()
    for source, target in raw_edges.itertuples(index=False):
        if source not in id_to_idx or target not in id_to_idx:
            continue
        u, v = id_to_idx[source], id_to_idx[target]
        if u == v:
            continue
        edges.add((u, v))
        edges.add((v, u))

    edge_index = torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
    neighbors = [[] for _ in range(len(node_ids))]
    for u, v in edges:
        neighbors[u].append(v)
    neighbors = [sorted(set(ns)) for ns in neighbors]

    return ChameleonData(
        x=torch.from_numpy(features),
        y=torch.from_numpy(labels),
        edge_index=edge_index,
        node_ids=node_ids,
        label_names=label_names,
        id_to_idx=id_to_idx,
        neighbors=neighbors,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_split(num_nodes: int, train_ratio: float, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_nodes)
    train_size = int(round(num_nodes * train_ratio))
    train_idx = np.sort(perm[:train_size])
    test_idx = np.sort(perm[train_size:])
    return torch.from_numpy(train_idx).long(), torch.from_numpy(test_idx).long()


def snowball_split(
    data: ChameleonData,
    train_ratio: float,
    seed: int,
    seeds_per_class: int = 10,
    max_neighbors: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    target_size = int(round(data.num_nodes * train_ratio))
    labels = data.y.numpy()

    selected: List[int] = []
    selected_set = set()
    for cls in range(data.num_classes):
        candidates = np.flatnonzero(labels == cls)
        take = min(seeds_per_class, len(candidates))
        chosen = rng.choice(candidates, size=take, replace=False).tolist()
        for node in chosen:
            if node not in selected_set and len(selected) < target_size:
                selected.append(int(node))
                selected_set.add(int(node))

    frontier = selected[:]
    while len(selected) < target_size and frontier:
        new_frontier: List[int] = []
        rng.shuffle(frontier)
        for node in frontier:
            candidates = [nbr for nbr in data.neighbors[node] if nbr not in selected_set]
            if not candidates:
                continue
            rng.shuffle(candidates)
            for nbr in candidates[:max_neighbors]:
                if nbr in selected_set:
                    continue
                selected.append(int(nbr))
                selected_set.add(int(nbr))
                new_frontier.append(int(nbr))
                if len(selected) >= target_size:
                    break
            if len(selected) >= target_size:
                break
        frontier = new_frontier

    if len(selected) < target_size:
        remaining = [idx for idx in range(data.num_nodes) if idx not in selected_set]
        fill = rng.choice(remaining, size=target_size - len(selected), replace=False).tolist()
        selected.extend(int(idx) for idx in fill)

    train_idx = np.array(sorted(selected[:target_size]), dtype=np.int64)
    train_set = set(train_idx.tolist())
    test_idx = np.array([idx for idx in range(data.num_nodes) if idx not in train_set], dtype=np.int64)
    return torch.from_numpy(train_idx).long(), torch.from_numpy(test_idx).long()


def make_masks(num_nodes: int, train_idx: torch.Tensor, test_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask[test_idx] = True
    return train_mask, test_mask


def edge_index_for_regime(edge_index: torch.Tensor, train_mask: torch.Tensor, regime: str) -> torch.Tensor:
    regime = regime.lower()
    if regime in {"no_graph", "nograph", "no-graph"}:
        return torch.empty((2, 0), dtype=torch.long)
    if regime in {"all", "all_edges", "full", "full_graph"}:
        return edge_index.clone()
    if regime in {"train", "orig", "original", "original_split"}:
        src, dst = edge_index
        train_src = train_mask[src]
        train_dst = train_mask[dst]
        if regime == "train":
            keep = train_src & train_dst
        else:
            keep = train_src == train_dst
        return edge_index[:, keep].contiguous()
    raise ValueError(f"Unknown edge regime: {regime}")


def build_split(
    data: ChameleonData,
    sampling: str,
    train_ratio: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    sampling = sampling.lower()
    if sampling == "random":
        train_idx, test_idx = random_split(data.num_nodes, train_ratio, seed)
    elif sampling == "snowball":
        train_idx, test_idx = snowball_split(data, train_ratio, seed)
    else:
        raise ValueError(f"Unknown sampling type: {sampling}")
    train_mask, test_mask = make_masks(data.num_nodes, train_idx, test_idx)
    return train_idx, test_idx, train_mask, test_mask


def drop_edges(edge_index: torch.Tensor, drop_rate: float, seed: int) -> torch.Tensor:
    if edge_index.numel() == 0 or drop_rate <= 0.0:
        return edge_index.clone()
    if drop_rate >= 1.0:
        return torch.empty((2, 0), dtype=torch.long)

    edge_cpu = edge_index.detach().cpu()
    src, dst = edge_cpu
    canonical = src < dst
    pairs = torch.stack([src[canonical], dst[canonical]], dim=1)
    if pairs.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    generator = torch.Generator().manual_seed(seed)
    keep = torch.rand(pairs.size(0), generator=generator) >= drop_rate
    kept_pairs = pairs[keep]
    if kept_pairs.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long)

    reverse_pairs = kept_pairs[:, [1, 0]]
    dropped = torch.cat([kept_pairs, reverse_pairs], dim=0)
    order = torch.argsort(dropped[:, 0] * max(int(edge_cpu.max().item()) + 1, 1) + dropped[:, 1])
    return dropped[order].t().contiguous()


def build_training_views(
    edge_train: torch.Tensor,
    drop_rate: float,
    seed: int,
    include_self_view: bool = True,
) -> dict[str, torch.Tensor]:
    views = {
        "clean": edge_train.clone(),
        "drop": drop_edges(edge_train, drop_rate=drop_rate, seed=seed),
    }
    if include_self_view:
        views["self"] = torch.empty((2, 0), dtype=torch.long)
    return views
