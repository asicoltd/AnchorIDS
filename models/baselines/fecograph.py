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
    """FeCoGraph (Mao et al., IEEE TIFS 2025): 2-layer GCN (64->32), projector (32), and label-aware SupCon (Eq. 12)."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 32,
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
            nn.Linear(2 * hidden_dim + in_edge_dim, hidden_dim),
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

    def _supcon_loss(self, feats: torch.Tensor, y: torch.Tensor, max_samples: int = 512) -> torch.Tensor:
        if feats.size(0) < 4:
            return feats.new_zeros(())
        if feats.size(0) > max_samples:
            idx = torch.randperm(feats.size(0), device=feats.device)[:max_samples]
            feats, y = feats[idx], y[idx]
        z = F.normalize(self.proj(feats.float()), dim=-1)
        sim = (z @ z.t()) / self.tau
        n = z.size(0)
        eye = torch.eye(n, device=z.device, dtype=torch.bool)
        pos_mask = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
        valid = pos_mask.sum(dim=1) > 0
        if not valid.any():
            return feats.new_zeros(())
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = torch.exp(sim) * (~eye).float()
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-8))
        mean_log_prob_pos = (pos_mask.float() * log_prob).sum(dim=1) / pos_mask.sum(dim=1).clamp(min=1)
        return -mean_log_prob_pos[valid].mean()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                y: torch.Tensor = None, **kwargs):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            self.last_aux_loss = None
            return x.new_zeros(0, self.edge_head[-1].out_features)
        agg_ea = scatter(edge_attr, edge_index[1], dim=0, dim_size=x.size(0), reduce="mean")
        x_in = torch.cat([x, agg_ea], dim=-1)
        h2 = self._encode(x_in, edge_index)
        u, v = edge_index[0], edge_index[1]
        edge_feats = torch.cat([h2[u], h2[v], edge_attr], dim=-1)
        if self.training and y is not None:
            self.last_aux_loss = 0.1 * self._supcon_loss(edge_feats, y)
        else:
            self.last_aux_loss = None
        return self.edge_head(edge_feats)
