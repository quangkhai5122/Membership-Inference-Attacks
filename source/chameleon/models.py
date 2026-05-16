from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv, SAGEConv


class GCN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim, cached=False, normalize=True)
        self.conv2 = GCNConv(hidden_dim, out_dim, cached=False, normalize=True)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class GraphSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean")
        self.conv2 = SAGEConv(hidden_dim, out_dim, aggr="mean")
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x, edge_index)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class GAT(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5, heads: int = 4):
        super().__init__()
        head_dim = max(1, hidden_dim // heads)
        self.conv1 = GATConv(
            in_dim,
            head_dim,
            heads=heads,
            concat=True,
            dropout=dropout,
            add_self_loops=True,
        )
        self.conv2 = GATConv(
            head_dim * heads,
            out_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.dropout(x, p=self.dropout, training=self.training)
        h = self.conv1(h, edge_index)
        h = F.elu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


def build_model(name: str, in_dim: int, hidden_dim: int, out_dim: int, dropout: float, gat_heads: int = 4) -> nn.Module:
    name = name.lower()
    if name == "gcn":
        return GCN(in_dim, hidden_dim, out_dim, dropout)
    if name in {"graphsage", "sage", "graph_sage"}:
        return GraphSAGE(in_dim, hidden_dim, out_dim, dropout)
    if name == "gat":
        return GAT(in_dim, hidden_dim, out_dim, dropout, heads=gat_heads)
    raise ValueError(f"Unknown model: {name}")
