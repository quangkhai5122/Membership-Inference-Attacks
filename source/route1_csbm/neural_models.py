from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .graph_ops import build_operator, graph_diagnostics
from .metrics import classifier_attack_metrics, distribution_diagnostics, scalar_attack_metrics
from .models import fit_ridge, outputs_from_logits, per_node_outputs
from .profiles import practical_proxy_profiles, structural_profiles
from .statistics import graph_blocks
from .types import GraphData, MembershipDesign
from .utils import stable_seed


# CuBLAS requires this variable to be present before the first CUDA context is
# created when PyTorch deterministic algorithms are enabled. ``setdefault``
# respects an explicit user/cluster policy while making the normal Route-1
# entry points reproducible without a shell-specific preamble.
_DEFAULT_CUBLAS_WORKSPACE_CONFIG = ":4096:8"
NEURAL_REPRODUCIBILITY_VERSION = 2
_workspace_was_configured = "CUBLAS_WORKSPACE_CONFIG" in os.environ
_previous_torch = sys.modules.get("torch")
_cuda_was_initialized_before_workspace = bool(
    not _workspace_was_configured
    and _previous_torch is not None
    and getattr(getattr(_previous_torch, "cuda", None), "is_initialized", lambda: False)()
)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", _DEFAULT_CUBLAS_WORKSPACE_CONFIG)


@dataclass(frozen=True)
class NeuralModelSpec:
    family: str
    hidden_dim: int = 64
    epochs: int = 200
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    dropout: float = 0.5
    device: str = "cpu"
    determinism: str = "strict"


def _require_torch():
    try:
        import torch
        from torch import nn
        from torch_geometric.nn import FAConv, GCNConv, SAGEConv
    except ImportError as exc:  # pragma: no cover - depends on optional environment
        raise RuntimeError(
            "E11 requires PyTorch and torch-geometric; run it in the configured gnn environment"
        ) from exc
    return torch, nn, GCNConv, SAGEConv, FAConv


def _edge_index(graph: GraphData, active_mask: np.ndarray | None, torch, device):
    rows, cols = graph.adjacency.nonzero()
    if active_mask is not None:
        keep = active_mask[rows] & active_mask[cols]
        rows, cols = rows[keep], cols[keep]
    return torch.as_tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)


def _model_class(family: str, input_dim: int, hidden_dim: int, output_dim: int, dropout: float):
    torch, nn, GCNConv, SAGEConv, FAConv = _require_torch()

    class LinearCE(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(input_dim, output_dim)

        def forward(self, x, edge_index):
            return self.linear(x)

    class GCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = GCNConv(input_dim, hidden_dim, cached=False)
            self.conv2 = GCNConv(hidden_dim, output_dim, cached=False)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index).relu()
            x = nn.functional.dropout(x, p=dropout, training=self.training)
            return self.conv2(x, edge_index)

    class GraphSAGE(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = SAGEConv(input_dim, hidden_dim, aggr="mean")
            self.conv2 = SAGEConv(hidden_dim, output_dim, aggr="mean")

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index).relu()
            x = nn.functional.dropout(x, p=dropout, training=self.training)
            return self.conv2(x, edge_index)

    class FAGCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.input = nn.Linear(input_dim, hidden_dim)
            self.conv1 = FAConv(hidden_dim, eps=0.1, dropout=dropout)
            self.conv2 = FAConv(hidden_dim, eps=0.1, dropout=dropout)
            self.output = nn.Linear(hidden_dim, output_dim)

        def forward(self, x, edge_index):
            x0 = self.input(x).relu()
            x = self.conv1(x0, x0, edge_index).relu()
            x = self.conv2(x, x0, edge_index).relu()
            return self.output(x)

    families = {
        "linear_ce": LinearCE,
        "gcn": GCN,
        "graphsage": GraphSAGE,
        "fagcn": FAGCN,
    }
    if family not in families:
        raise ValueError(f"Unknown neural model family {family!r}; choose from {sorted(families)}")
    return families[family]()


def _seed_torch(seed: int, torch, *, device, policy: str) -> dict[str, Any]:
    policy = str(policy).lower()
    if policy not in {"strict", "warn", "off"}:
        raise ValueError("determinism must be one of: strict, warn, off")
    cuda_requested = device.type == "cuda"
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
    if cuda_requested and policy in {"strict", "warn"} and workspace not in {
        ":4096:8",
        ":16:8",
    }:
        raise RuntimeError(
            "CUDA deterministic training requires CUBLAS_WORKSPACE_CONFIG="
            ":4096:8 or :16:8 before CUDA initialization"
        )
    if cuda_requested and policy == "strict" and _cuda_was_initialized_before_workspace:
        raise RuntimeError(
            "CUDA was initialized before CUBLAS_WORKSPACE_CONFIG was set. Restart "
            "the Python process and launch E11 through scripts/run_route1_research.py."
        )

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if policy == "off":
        torch.use_deterministic_algorithms(False)
    else:
        torch.use_deterministic_algorithms(True, warn_only=policy == "warn")
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = policy != "off"
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    return {
        "determinism_policy": policy,
        "deterministic_algorithms_enabled": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "deterministic_algorithms_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "cublas_workspace_config": workspace,
        "cudnn_deterministic": bool(
            getattr(torch.backends.cudnn, "deterministic", False)
        ),
        "cudnn_benchmark": bool(getattr(torch.backends.cudnn, "benchmark", False)),
        "tf32_disabled": True,
    }


def train_and_infer(
    graph: GraphData,
    membership: MembershipDesign,
    spec: NeuralModelSpec,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Train with explicit label/node semantics and query on the full graph."""

    torch, nn, _, _, _ = _require_torch()
    if spec.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device {spec.device!r}, but CUDA is unavailable")
    device = torch.device(spec.device)
    reproducibility = _seed_torch(
        seed,
        torch,
        device=device,
        policy=spec.determinism,
    )
    classes = np.unique(graph.y)
    class_index = np.searchsorted(classes, graph.y)
    x = torch.as_tensor(graph.x, dtype=torch.float32, device=device)
    y = torch.as_tensor(class_index, dtype=torch.long, device=device)
    train_mask = torch.as_tensor(membership.member_mask, dtype=torch.bool, device=device)
    train_active = None if membership.unit == "label" else membership.member_mask
    train_edges = _edge_index(graph, train_active, torch, device)
    query_edges = _edge_index(graph, None, torch, device)
    model = _model_class(
        spec.family,
        graph.num_features,
        int(spec.hidden_dim),
        int(classes.size),
        float(spec.dropout),
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(spec.learning_rate),
        weight_decay=float(spec.weight_decay),
    )
    final_loss = np.nan
    model.train()
    for _ in range(int(spec.epochs)):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, train_edges)
        loss = nn.functional.cross_entropy(logits[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())
    model.eval()
    with torch.no_grad():
        logits = model(x, query_edges).detach().cpu().numpy().astype(np.float64)
    diagnostics = {
        "model_family": spec.family,
        "model_seed": int(seed),
        "device": str(device),
        "epochs": int(spec.epochs),
        "hidden_dim": int(spec.hidden_dim),
        "learning_rate": float(spec.learning_rate),
        "weight_decay": float(spec.weight_decay),
        "dropout": float(spec.dropout),
        **reproducibility,
        "torch_version": str(torch.__version__),
        "torch_cuda_version": str(torch.version.cuda),
        "torch_cudnn_version": (
            int(torch.backends.cudnn.version())
            if torch.backends.cudnn.is_available()
            else None
        ),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "cuda_device_name": (
            torch.cuda.get_device_name(device) if device.type == "cuda" else ""
        ),
        "final_training_loss": final_loss,
        "train_edge_count": int(train_edges.shape[1]),
        "query_edge_count": int(query_edges.shape[1]),
        "supports_exact_leverage": False,
        "supports_fixed_design_loo": False,
        "supports_linear_alignment": False,
        "supports_closed_form_neighbor_effect": False,
    }
    return logits, classes, diagnostics


def _auxiliary_crossfit_predictions(
    graph: GraphData, design: np.ndarray, ridge: float, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.zeros(graph.num_nodes, dtype=np.int8)
    for label in np.unique(graph.y):
        nodes = np.flatnonzero(graph.y == label)
        rng.shuffle(nodes)
        folds[nodes[1::2]] = 1
    predictions = np.empty_like(graph.y)
    for fold in (0, 1):
        fit = fit_ridge(design, graph.y, folds != fold, ridge)
        output = per_node_outputs(fit, design, graph.y)
        predictions[folds == fold] = output["prediction"][folds == fold]
    return predictions


def evaluate_architecture_condition(
    graph: GraphData,
    membership: MembershipDesign,
    spec: NeuralModelSpec,
    *,
    condition_metadata: dict[str, Any],
    model_seed: int,
    attack_seed: int,
    attack_repeats: int = 3,
    bootstrap_blocks: int = 20,
    auxiliary_ridge: float = 0.1,
) -> dict[str, pd.DataFrame]:
    logits, classes, training = train_and_infer(
        graph, membership, spec, seed=model_seed
    )
    outputs = outputs_from_logits(logits, graph.y, classes=classes)
    full_operator = build_operator(graph.adjacency, aggregation="mean")
    full_profiles = structural_profiles(graph, full_operator)
    auxiliary_predictions = _auxiliary_crossfit_predictions(
        graph,
        full_operator.aggregate(graph.x),
        auxiliary_ridge,
        stable_seed(attack_seed, "aux-ridge-crossfit"),
    )
    practical = practical_proxy_profiles(graph, full_operator, auxiliary_predictions).rename(
        columns={
            "proxy_prediction_agreement": "proxy_aux_ridge_prediction_agreement"
        }
    )
    practical["proxy_crossfit_prediction_agreement"] = practical[
        "proxy_aux_ridge_prediction_agreement"
    ]
    blocks = graph_blocks(
        graph.adjacency, min(int(bootstrap_blocks), graph.num_nodes), seed=attack_seed
    )
    node = full_profiles.merge(practical, on="node_id")
    node["membership"] = membership.member_mask.astype(np.int8)
    node["class_label"] = graph.y
    node["propensity"] = membership.propensity
    node["block_id"] = blocks
    for name in ("margin", "logistic_loss", "squared_loss", "confidence", "correct"):
        node[name] = outputs[name]
    node["leverage"] = np.nan
    node["classifier_alignment"] = np.nan
    node["neighbor_inference_mean"] = np.nan
    node["neighbor_inference_sum"] = np.nan
    node["neighbor_composite_sum"] = np.nan
    for key, value in condition_metadata.items():
        node[key] = value
    node["graph_id"] = graph.graph_id
    node["split_id"] = membership.split_id
    node["membership_unit"] = membership.unit
    node["sampler"] = membership.sampler
    node["query_protocol"] = "full_symmetric"
    node["aggregation"] = "architecture_native"
    node["model_family"] = spec.family
    node["graph_seed"] = graph.metadata.get("seed", np.nan)
    node["membership_seed"] = membership.seed
    node["model_seed"] = int(model_seed)
    node["attack_seed"] = int(attack_seed)
    node["propensity_method"] = membership.propensity_method

    labels = node["membership"].to_numpy(int)
    trial: dict[str, Any] = {
        **condition_metadata,
        **training,
        "graph_id": graph.graph_id,
        "split_id": membership.split_id,
        "membership_unit": membership.unit,
        "sampler": membership.sampler,
        "query_protocol": "full_symmetric",
        "aggregation": "architecture_native",
        "model_family": spec.family,
        "model_semantics_version": 1,
        "learned_attack_evaluation_unit": "reported_per_attack_in_split_strategy",
        "member_accuracy": float(node.loc[node.membership == 1, "correct"].mean()),
        "nonmember_accuracy": float(node.loc[node.membership == 0, "correct"].mean()),
        "member_logistic_risk": float(node.loc[node.membership == 1, "logistic_loss"].mean()),
        "nonmember_logistic_risk": float(node.loc[node.membership == 0, "logistic_loss"].mean()),
        "member_squared_risk": float(node.loc[node.membership == 1, "squared_loss"].mean()),
        "nonmember_squared_risk": float(node.loc[node.membership == 0, "squared_loss"].mean()),
        "mean_Psi": float(np.nanmean(node["Psi"])),
        "var_Psi": float(np.nanvar(node["Psi"])),
        "member_mean_Psi": float(np.nanmean(node.loc[node.membership == 1, "Psi"])),
        "nonmember_mean_Psi": float(np.nanmean(node.loc[node.membership == 0, "Psi"])),
        **graph_diagnostics(graph.adjacency),
    }
    for name, values, lower in (
        ("margin", node["margin"].to_numpy(float), False),
        ("logistic_loss", node["logistic_loss"].to_numpy(float), True),
        ("squared_loss", node["squared_loss"].to_numpy(float), True),
    ):
        for key, value in scalar_attack_metrics(labels, values, lower_is_member=lower).items():
            trial[f"attack_{name}_{key}"] = value
    if np.all(np.isfinite(node["propensity"])):
        for key, value in scalar_attack_metrics(
            labels, node["propensity"], lower_is_member=False
        ).items():
            trial[f"attack_propensity_{key}"] = value

    attack_sets = {
        "loss_only": ["logistic_loss"],
        "struct_oracle": ["H", "V", "Psi", "degree"],
        "struct_practical": [
            "proxy_degree",
            "proxy_V",
            "proxy_feature_cosine",
            "proxy_neighbor_feature_dispersion",
        ],
        "joint_oracle_loss": ["H", "V", "Psi", "degree", "logistic_loss"],
        "joint_practical_loss": [
            "proxy_degree",
            "proxy_V",
            "proxy_feature_cosine",
            "proxy_neighbor_feature_dispersion",
            "proxy_aux_ridge_prediction_agreement",
            "logistic_loss",
        ],
    }
    for name, columns in attack_sets.items():
        values = node[columns].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        metrics = classifier_attack_metrics(
            values,
            labels,
            blocks,
            seed=stable_seed(attack_seed, name),
            repeats=attack_repeats,
        )
        for key, value in metrics.items():
            trial[f"classifier_{name}_{key}"] = value

    diagnostics = []
    for observation in ("margin", "logistic_loss", "squared_loss"):
        for record in distribution_diagnostics(
            node[observation].to_numpy(float), labels, node["Psi"].to_numpy(float)
        ):
            diagnostics.append(
                {
                    **condition_metadata,
                    "graph_id": graph.graph_id,
                    "split_id": membership.split_id,
                    "membership_unit": membership.unit,
                    "sampler": membership.sampler,
                    "query_protocol": "full_symmetric",
                    "model_family": spec.family,
                    "observation": observation,
                    **record,
                }
            )
    chance = 1.0 / max(len(classes), 1)
    nonmember_accuracy = float(trial["nonmember_accuracy"])
    utility_margin = float(condition_metadata.get("utility_margin_above_chance", 0.05))
    utility_ok = bool(np.isfinite(nonmember_accuracy) and nonmember_accuracy >= chance + utility_margin)
    determinism_ok = bool(
        training["determinism_policy"] == "strict"
        and training["deterministic_algorithms_enabled"]
        and not training["deterministic_algorithms_warn_only"]
        and (
            not str(training["device"]).startswith("cuda")
            or training["cublas_workspace_config"] in {":4096:8", ":16:8"}
        )
    )
    checks = pd.DataFrame(
        [
            {
                **condition_metadata,
                "graph_id": graph.graph_id,
                "split_id": membership.split_id,
                "model_family": spec.family,
                "check_id": "E11_determinism_runtime",
                "estimate": float(determinism_ok),
                "criterion": "strict deterministic algorithms, no warn-only, valid CuBLAS workspace on CUDA",
                "decision": (
                    "SUPPORTED_STRICT_DETERMINISM"
                    if determinism_ok
                    else "INCONCLUSIVE_NONDETERMINISTIC_RUNTIME"
                ),
            },
            {
                **condition_metadata,
                "graph_id": graph.graph_id,
                "split_id": membership.split_id,
                "model_family": spec.family,
                "check_id": "E11_utility_gate",
                "estimate": nonmember_accuracy,
                "criterion": f">= chance ({chance:g}) + margin ({utility_margin:g})",
                "decision": "SUPPORTED" if utility_ok else "INCONCLUSIVE_DEGENERATE_MODEL",
            },
            {
                **condition_metadata,
                "graph_id": graph.graph_id,
                "split_id": membership.split_id,
                "model_family": spec.family,
                "check_id": "E11_capability_declaration",
                "estimate": 0.0,
                "criterion": "neural models must not report ridge-only exact quantities",
                "decision": "SUPPORTED",
            },
        ]
    )
    training_table = pd.DataFrame([{**condition_metadata, **training}])
    return {
        "node_records": node,
        "trial_metrics": pd.DataFrame([trial]),
        "diagnostics": pd.DataFrame(diagnostics),
        "scientific_checks": checks,
        "training_diagnostics": training_table,
    }
