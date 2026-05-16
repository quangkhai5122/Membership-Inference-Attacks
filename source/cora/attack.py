from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn import metrics
from sklearn.preprocessing import StandardScaler


@dataclass
class AttackResult:
    auc: float
    advantage: float
    accuracy: float


class AttackMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _membership_arrays(train_mask: torch.Tensor, test_mask: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    member = train_mask.cpu().numpy().astype(bool)
    nonmember = test_mask.cpu().numpy().astype(bool)
    keep = member | nonmember
    membership = np.zeros(len(keep), dtype=np.int64)
    membership[member] = 1
    node_indices = np.flatnonzero(keep)
    return keep, membership[keep], node_indices


def collect_attack_features(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    edge_index: torch.Tensor,
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(x.to(device), edge_index.to(device))
        probs = F.softmax(logits, dim=1)
        losses = F.cross_entropy(logits, y.to(device), reduction="none").unsqueeze(1)
        attack_x = torch.cat([probs, losses], dim=1).cpu().numpy()

    keep, membership, node_indices = _membership_arrays(train_mask, test_mask)
    return attack_x[keep], membership, node_indices


def pairwise_js_features(probs_by_view: dict[str, torch.Tensor]) -> tuple[list[torch.Tensor], dict[str, float]]:
    features = []
    metrics_by_name: dict[str, float] = {}
    for left, right in combinations(probs_by_view.keys(), 2):
        probs_left = probs_by_view[left].clamp_min(1e-12)
        probs_right = probs_by_view[right].clamp_min(1e-12)
        mean_probs = 0.5 * (probs_left + probs_right)
        js = 0.5 * (
            (probs_left * (probs_left.log() - mean_probs.log())).sum(dim=1, keepdim=True)
            + (probs_right * (probs_right.log() - mean_probs.log())).sum(dim=1, keepdim=True)
        )
        features.append(js)
        metrics_by_name[f"posterior_js_{left}_{right}_mean"] = float(js.mean().item())
    return features, metrics_by_name


def collect_exposure_attack_features(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    edge_views: dict[str, torch.Tensor],
    train_mask: torch.Tensor,
    test_mask: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    model.eval()
    probs_by_view: dict[str, torch.Tensor] = {}
    feature_parts: list[torch.Tensor] = []
    with torch.no_grad():
        for name, edge_index in edge_views.items():
            logits = model(x.to(device), edge_index.to(device))
            probs = F.softmax(logits, dim=1)
            losses = F.cross_entropy(logits, y.to(device), reduction="none").unsqueeze(1)
            probs_by_view[name] = probs
            feature_parts.extend([probs, losses])
        js_parts, drift_metrics = pairwise_js_features(probs_by_view)
        feature_parts.extend(js_parts)
        attack_x = torch.cat(feature_parts, dim=1).cpu().numpy()

    keep, membership, node_indices = _membership_arrays(train_mask, test_mask)
    return attack_x[keep], membership, node_indices, drift_metrics


def _known_unknown_split(membership: np.ndarray, known_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    known_parts: List[np.ndarray] = []
    unknown_parts: List[np.ndarray] = []
    for cls in [0, 1]:
        idx = np.flatnonzero(membership == cls)
        rng.shuffle(idx)
        known_size = int(round(len(idx) * known_ratio))
        known_parts.append(idx[:known_size])
        unknown_parts.append(idx[known_size:])
    known = np.concatenate(known_parts)
    unknown = np.concatenate(unknown_parts)
    rng.shuffle(known)
    rng.shuffle(unknown)
    return known, unknown


def membership_advantage(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = metrics.roc_curve(labels, scores)
    return float(np.max(tpr - fpr))


def train_attack_model(
    attack_x: np.ndarray,
    membership: np.ndarray,
    seed: int,
    known_ratio: float = 0.8,
    epochs: int = 300,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    device: torch.device | None = None,
) -> AttackResult:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    known_idx, unknown_idx = _known_unknown_split(membership, known_ratio, seed)
    scaler = StandardScaler()
    x_known = scaler.fit_transform(attack_x[known_idx]).astype(np.float32)
    x_unknown = scaler.transform(attack_x[unknown_idx]).astype(np.float32)
    y_known = membership[known_idx].astype(np.float32)
    y_unknown = membership[unknown_idx].astype(np.float32)

    torch.manual_seed(seed)
    model = AttackMLP(x_known.shape[1], hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_tensor = torch.from_numpy(x_known).to(device)
    y_tensor = torch.from_numpy(y_known).to(device)

    model.train()
    for _ in range(epochs):
        logits = model(x_tensor)
        loss = F.binary_cross_entropy_with_logits(logits, y_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        test_scores = torch.sigmoid(model(torch.from_numpy(x_unknown).to(device))).cpu().numpy()

    auc = float(metrics.roc_auc_score(y_unknown, test_scores))
    adv = membership_advantage(y_unknown, test_scores)
    acc = float(((test_scores >= 0.5).astype(np.int64) == y_unknown.astype(np.int64)).mean())
    return AttackResult(auc=auc, advantage=adv, accuracy=acc)


def repeated_attack(
    attack_x: np.ndarray,
    membership: np.ndarray,
    seed: int,
    repeats: int,
    known_ratio: float,
    epochs: int,
    lr: float,
    hidden_dim: int,
    device: torch.device,
) -> Dict[str, float]:
    results = [
        train_attack_model(
            attack_x,
            membership,
            seed=seed + repeat,
            known_ratio=known_ratio,
            epochs=epochs,
            lr=lr,
            hidden_dim=hidden_dim,
            device=device,
        )
        for repeat in range(repeats)
    ]
    aucs = np.array([r.auc for r in results], dtype=np.float64)
    advs = np.array([r.advantage for r in results], dtype=np.float64)
    accs = np.array([r.accuracy for r in results], dtype=np.float64)
    return {
        "attack_auc_mean": float(aucs.mean()),
        "attack_auc_std": float(aucs.std(ddof=0)),
        "attack_adv_mean": float(advs.mean()),
        "attack_adv_std": float(advs.std(ddof=0)),
        "attack_acc_mean": float(accs.mean()),
        "attack_acc_std": float(accs.std(ddof=0)),
    }
