"""
FeCoGraph (Mao et al., IEEE TIFS 2025)
======================================
GRACE-style 2-layer GCN encoder with edge-augmented node features, ELU
projection head, and contrastive auxiliary loss (tau=0.2) adapted for
centralized 10s snapshot classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import scatter


class FeCoGraph(nn.Module):
    """FeCoGraph: 2-layer GCN with edge-augmented node features, projector, and contrastive loss."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 48,
                 num_classes: int = 10, dropout: float = 0.2, tau: float = 0.2, bidir: bool = False):
        super().__init__()
        self.bidir = bool(bidir)
        self.tau = tau
        self.last_aux_loss = None
        in_c = in_node_dim + in_edge_dim
        self.conv1 = GCNConv(in_c, 2 * hidden_dim)
        self.conv2 = GCNConv(2 * hidden_dim, hidden_dim)
        self.norm1 = nn.BatchNorm1d(2 * hidden_dim)
        self.norm2 = nn.BatchNorm1d(hidden_dim)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.edge_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + in_edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def _encode(self, x_in: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h1 = self.conv1(x_in, edge_index)
        if h1.size(0) > 1:
            h1 = self.norm1(h1)
        h1 = self.dropout(F.relu(h1))
        h2 = self.conv2(h1, edge_index)
        if h2.size(0) > 1:
            h2 = self.norm2(h2)
        return F.relu(h2)

    def _grace_loss(self, z1: torch.Tensor, z2: torch.Tensor, max_nodes: int = 512) -> torch.Tensor:
        if z1.size(0) < 2:
            return z1.new_zeros(())
        if z1.size(0) > max_nodes:
            idx = torch.randperm(z1.size(0), device=z1.device)[:max_nodes]
            z1, z2 = z1[idx], z2[idx]
        p1 = F.normalize(self.proj(z1.float()), dim=-1)
        p2 = F.normalize(self.proj(z2.float()), dim=-1)
        sim12 = (p1 @ p2.t()) / self.tau
        labels = torch.arange(p1.size(0), device=p1.device)
        return 0.5 * (F.cross_entropy(sim12, labels) + F.cross_entropy(sim12.t(), labels))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            self.last_aux_loss = None
            return x.new_zeros(0, self.edge_head[-1].out_features)
        agg_ea = scatter(edge_attr, edge_index[1], dim=0, dim_size=x.size(0), reduce="mean")
        x_in = torch.cat([x, agg_ea], dim=-1)
        h2 = self._encode(x_in, edge_index)
        if self.training:
            x_aug = F.dropout(x_in, p=0.2, training=True)
            h2_aug = self._encode(x_aug, edge_index)
            self.last_aux_loss = 0.1 * self._grace_loss(h2, h2_aug)
        else:
            self.last_aux_loss = None
        u, v = edge_index[0], edge_index[1]
        edge_feats = torch.cat([h2[u], h2[v], edge_attr], dim=-1)
        return self.edge_head(edge_feats)
