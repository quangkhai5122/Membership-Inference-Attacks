from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt
from typing import Dict

import numpy as np
from sklearn import metrics
from sklearn.linear_model import LogisticRegression


REGIMES = ("orig", "all_edges", "no_graph")


@dataclass(frozen=True)
class SyntheticConfig:
    num_nodes: int = 600
    feature_dim: int = 16
    train_ratio: float = 0.5
    avg_degree: float = 12.0
    global_homophily: float = 0.7
    rho_gap: float = 0.2
    feature_signal: float = 1.0
    feature_noise: float = 1.0
    sampling: str = "random"
    seed: int = 1000


@dataclass(frozen=True)
class SyntheticGraph:
    x: np.ndarray
    y: np.ndarray
    member_mask: np.ndarray
    edge_index: np.ndarray
    target_member_rho: float
    target_nonmember_rho: float


def rho_from_homophily(homophily: float) -> float:
    return 2.0 * homophily - 1.0


def homophily_from_rho(rho: float) -> float:
    return 0.5 * (rho + 1.0)


def _balanced_labels(num_nodes: int, rng: np.random.Generator) -> np.ndarray:
    labels = np.ones(num_nodes, dtype=np.int64)
    labels[: num_nodes // 2] = -1
    rng.shuffle(labels)
    return labels


def _feature_matrix(labels: np.ndarray, config: SyntheticConfig, rng: np.random.Generator) -> np.ndarray:
    direction = np.zeros(config.feature_dim, dtype=np.float64)
    direction[0] = config.feature_signal
    means = labels[:, None] * direction[None, :]
    noise = rng.normal(scale=config.feature_noise, size=(labels.size, config.feature_dim))
    return means + noise


def _make_edge_index(
    labels: np.ndarray,
    member_mask: np.ndarray,
    member_rho: float,
    nonmember_rho: float,
    avg_degree: float,
    rng: np.random.Generator,
) -> np.ndarray:
    num_nodes = labels.size
    upper_i, upper_j = np.triu_indices(num_nodes, k=1)
    same_label = labels[upper_i] == labels[upper_j]
    node_rho = np.where(member_mask, member_rho, nonmember_rho)
    pair_rho = 0.5 * (node_rho[upper_i] + node_rho[upper_j])
    sign = np.where(same_label, 1.0, -1.0)
    base_prob = avg_degree / max(num_nodes - 1, 1)
    probs = np.clip(base_prob * (1.0 + pair_rho * sign), 0.0, 1.0)
    keep = rng.random(probs.size) < probs
    if not np.any(keep):
        return np.empty((2, 0), dtype=np.int64)
    src = upper_i[keep]
    dst = upper_j[keep]
    edges = np.concatenate(
        [
            np.stack([src, dst], axis=0),
            np.stack([dst, src], axis=0),
        ],
        axis=1,
    )
    return edges.astype(np.int64, copy=False)


def _random_membership(num_nodes: int, train_ratio: float, rng: np.random.Generator) -> np.ndarray:
    member_mask = np.zeros(num_nodes, dtype=bool)
    train_size = int(round(num_nodes * train_ratio))
    member_mask[rng.permutation(num_nodes)[:train_size]] = True
    return member_mask


def _snowball_membership(
    edge_index: np.ndarray,
    labels: np.ndarray,
    train_ratio: float,
    rng: np.random.Generator,
    seeds_per_class: int = 3,
) -> np.ndarray:
    target_size = int(round(labels.size * train_ratio))
    neighbors = [[] for _ in range(labels.size)]
    for src, dst in edge_index.T:
        neighbors[int(src)].append(int(dst))

    selected: list[int] = []
    selected_set: set[int] = set()
    for label in (-1, 1):
        candidates = np.flatnonzero(labels == label)
        chosen = rng.choice(candidates, size=min(seeds_per_class, candidates.size), replace=False)
        for node in chosen.tolist():
            selected.append(int(node))
            selected_set.add(int(node))

    frontier = selected[:]
    while len(selected) < target_size and frontier:
        next_frontier: list[int] = []
        rng.shuffle(frontier)
        for node in frontier:
            same_label_neighbors = [nbr for nbr in neighbors[node] if labels[nbr] == labels[node] and nbr not in selected_set]
            other_neighbors = [nbr for nbr in neighbors[node] if nbr not in selected_set and nbr not in same_label_neighbors]
            rng.shuffle(same_label_neighbors)
            rng.shuffle(other_neighbors)
            for nbr in same_label_neighbors + other_neighbors:
                selected.append(int(nbr))
                selected_set.add(int(nbr))
                next_frontier.append(int(nbr))
                if len(selected) >= target_size:
                    break
            if len(selected) >= target_size:
                break
        frontier = next_frontier

    if len(selected) < target_size:
        remaining = np.array([idx for idx in range(labels.size) if idx not in selected_set], dtype=np.int64)
        fill = rng.choice(remaining, size=target_size - len(selected), replace=False)
        selected.extend(int(node) for node in fill.tolist())

    mask = np.zeros(labels.size, dtype=bool)
    mask[np.array(selected[:target_size], dtype=np.int64)] = True
    return mask


def generate_graph(config: SyntheticConfig) -> SyntheticGraph:
    rng = np.random.default_rng(config.seed)
    labels = _balanced_labels(config.num_nodes, rng)
    features = _feature_matrix(labels, config, rng)
    global_rho = rho_from_homophily(config.global_homophily)

    if config.sampling == "random":
        member_mask = _random_membership(config.num_nodes, config.train_ratio, rng)
        member_rho = float(np.clip(global_rho + 0.5 * config.rho_gap, -0.95, 0.95))
        nonmember_rho = float(np.clip(global_rho - 0.5 * config.rho_gap, -0.95, 0.95))
        edge_index = _make_edge_index(labels, member_mask, member_rho, nonmember_rho, config.avg_degree, rng)
    elif config.sampling == "snowball":
        provisional_mask = np.zeros(config.num_nodes, dtype=bool)
        base_graph = _make_edge_index(labels, provisional_mask, global_rho, global_rho, config.avg_degree, rng)
        member_mask = _snowball_membership(base_graph, labels, config.train_ratio, rng)
        member_rho = global_rho
        nonmember_rho = global_rho
        edge_index = base_graph
    else:
        raise ValueError(f"Unknown sampling: {config.sampling}")

    return SyntheticGraph(
        x=features,
        y=labels,
        member_mask=member_mask,
        edge_index=edge_index,
        target_member_rho=member_rho,
        target_nonmember_rho=nonmember_rho,
    )


def edge_index_for_regime(edge_index: np.ndarray, member_mask: np.ndarray, regime: str) -> np.ndarray:
    if regime == "no_graph":
        return np.empty((2, 0), dtype=np.int64)
    if regime == "all_edges":
        return edge_index.copy()
    if regime in {"train", "orig"}:
        src, dst = edge_index
        same_membership = member_mask[src] == member_mask[dst]
        if regime == "train":
            keep = member_mask[src] & member_mask[dst]
        else:
            keep = same_membership
        return edge_index[:, keep]
    raise ValueError(f"Unknown regime: {regime}")


def aggregate_features(x: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    if edge_index.size == 0:
        return x.copy()
    src, dst = edge_index
    sums = np.zeros_like(x)
    counts = np.zeros(x.shape[0], dtype=np.float64)
    np.add.at(sums, src, x[dst])
    np.add.at(counts, src, 1.0)
    result = x.copy()
    nonzero = counts > 0
    result[nonzero] = sums[nonzero] / counts[nonzero, None]
    return result


def fit_linearized_gcn(graph: SyntheticGraph) -> LogisticRegression:
    train_edges = edge_index_for_regime(graph.edge_index, graph.member_mask, "train")
    train_x = aggregate_features(graph.x, train_edges)[graph.member_mask]
    train_y = (graph.y[graph.member_mask] > 0).astype(np.int64)
    model = LogisticRegression(max_iter=500, solver="lbfgs")
    model.fit(train_x, train_y)
    return model


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + erf(value / sqrt(2.0)))


def _attack_metrics(losses: np.ndarray, member_mask: np.ndarray) -> Dict[str, float]:
    labels = member_mask.astype(np.int64)
    scores = -losses
    fpr, tpr, _ = metrics.roc_curve(labels, scores)
    return {
        "attack_auc": float(metrics.roc_auc_score(labels, scores)),
        "attack_adv": float(np.max(tpr - fpr)),
    }


def local_homophily_stats(edge_index: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    if edge_index.size == 0:
        return {
            "local_homophily": 0.0,
            "rho": 0.0,
            "avg_degree": 0.0,
        }
    src, dst = edge_index
    degrees = np.bincount(src, minlength=labels.size).astype(np.float64)
    same = (labels[src] == labels[dst]).astype(np.float64)
    same_counts = np.bincount(src, weights=same, minlength=labels.size)
    valid = mask & (degrees > 0)
    if not np.any(valid):
        return {
            "local_homophily": 0.0,
            "rho": 0.0,
            "avg_degree": 0.0,
        }
    local_h = same_counts[valid] / degrees[valid]
    rho = 2.0 * local_h - 1.0
    return {
        "local_homophily": float(local_h.mean()),
        "rho": float(rho.mean()),
        "avg_degree": float(degrees[valid].mean()),
    }


def global_edge_homophily(edge_index: np.ndarray, labels: np.ndarray) -> float:
    if edge_index.size == 0:
        return 0.0
    src, dst = edge_index
    keep = src < dst
    if not np.any(keep):
        return 0.0
    return float((labels[src[keep]] == labels[dst[keep]]).mean())


def evaluate_regime(
    graph: SyntheticGraph,
    model: LogisticRegression,
    regime: str,
    config: SyntheticConfig,
) -> Dict[str, float]:
    edge_eval = edge_index_for_regime(graph.edge_index, graph.member_mask, regime)
    embedded = aggregate_features(graph.x, edge_eval)
    logits = model.decision_function(embedded)
    margins = graph.y * logits
    losses = np.logaddexp(0.0, -margins)
    member_mask = graph.member_mask
    nonmember_mask = ~member_mask

    member_h = local_homophily_stats(edge_eval, graph.y, member_mask)
    nonmember_h = local_homophily_stats(edge_eval, graph.y, nonmember_mask)
    psi_member = sqrt(member_h["avg_degree"]) * abs(member_h["rho"])
    psi_nonmember = sqrt(nonmember_h["avg_degree"]) * abs(nonmember_h["rho"])
    psi_gap = psi_member - psi_nonmember
    member_margin = float(margins[member_mask].mean())
    nonmember_margin = float(margins[nonmember_mask].mean())
    member_loss = float(losses[member_mask].mean())
    nonmember_loss = float(losses[nonmember_mask].mean())
    loss_gap = nonmember_loss - member_loss
    pooled_loss_std = float(losses.std(ddof=0))
    gaussian_adv = 0.0 if pooled_loss_std == 0.0 else 2.0 * _normal_cdf(loss_gap / (2.0 * pooled_loss_std)) - 1.0
    proxy_member_margin = config.feature_signal * psi_member / max(config.feature_noise, 1e-12)
    proxy_nonmember_margin = config.feature_signal * psi_nonmember / max(config.feature_noise, 1e-12)
    proxy_loss_gap = float(np.logaddexp(0.0, -proxy_nonmember_margin) - np.logaddexp(0.0, -proxy_member_margin))
    proxy_adv = 0.0 if pooled_loss_std == 0.0 else 2.0 * _normal_cdf(proxy_loss_gap / (2.0 * pooled_loss_std)) - 1.0
    attack = _attack_metrics(losses, member_mask)

    return {
        "regime": regime,
        "global_edge_homophily": global_edge_homophily(edge_eval, graph.y),
        "member_local_homophily": member_h["local_homophily"],
        "nonmember_local_homophily": nonmember_h["local_homophily"],
        "member_rho": member_h["rho"],
        "nonmember_rho": nonmember_h["rho"],
        "rho_gap": member_h["rho"] - nonmember_h["rho"],
        "member_avg_degree": member_h["avg_degree"],
        "nonmember_avg_degree": nonmember_h["avg_degree"],
        "psi_member": psi_member,
        "psi_nonmember": psi_nonmember,
        "psi_gap": psi_gap,
        "member_margin_mean": member_margin,
        "nonmember_margin_mean": nonmember_margin,
        "margin_gap": member_margin - nonmember_margin,
        "member_loss_mean": member_loss,
        "nonmember_loss_mean": nonmember_loss,
        "loss_gap": loss_gap,
        "loss_std": pooled_loss_std,
        "gaussian_adv_from_loss_gap": gaussian_adv,
        "theory_proxy_loss_gap": proxy_loss_gap,
        "theory_proxy_attack_adv": proxy_adv,
        **attack,
    }

