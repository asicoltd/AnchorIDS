"""
Edge-MLP: Tabular Flow-Endpoint Baseline
========================================
Concatenates source/destination node summaries and edge attributes into an MLP
with zero graph message passing.
"""

import torch
import torch.nn as nn


class EdgeMLP(nn.Module):
    """Tabular Edge-MLP baseline with zero graph message passing."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 128,
                 num_classes: int = 10, dropout: float = 0.15, bidir: bool = False):
        super().__init__()
        self.bidir = False
        in_d = 2 * in_node_dim + in_edge_dim
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.net[-1].out_features)
        feats = torch.cat([x[edge_index[0]], x[edge_index[1]], edge_attr], dim=-1)
        return self.net(feats)
