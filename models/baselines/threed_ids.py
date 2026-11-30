"""
3D-IDS (Qiu et al., ACM SIGKDD 2023)
====================================
Statistical decorrelation loss, duration-gated representational edge
disentanglement, and 2-stage Runge-Kutta (RK2) Perona-Malik anisotropic
diffusion with sigma(r) = exp(-|r|).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter


class PeronaMalikDiffusionConv(MessagePassing):
    """Continuous Perona-Malik anisotropic diffusion (sigma(r)=exp(-|r|)) integrated with RK2."""

    def __init__(self, hidden_dim: int, k_param: float = 1.0, tau: float = 0.5, dropout: float = 0.1):
        super().__init__(aggr="add")
        self.k_param = k_param
        self.tau = tau
        self.dropout = dropout
        self.lin_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.lin_diff = nn.Linear(hidden_dim, hidden_dim)

    def _pm_step(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        z = self.lin_k(x)
        diff_out = self.propagate(edge_index, x=z)
        return self.lin_diff(diff_out)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x
        k1 = self._pm_step(x, edge_index)
        k2 = self._pm_step(x + 0.5 * self.tau * k1, edge_index)
        new_x = x + self.tau * F.relu(k2)
        return F.dropout(new_x, p=self.dropout, training=self.training)

    def message(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        diff = (x_j - x_i) / (self.k_param + 1e-6)
        coeff = torch.exp(-diff.abs().clamp(max=10.0))
        return coeff * diff


class ThreeD_IDS(nn.Module):
    """3D-IDS: Statistical decorrelation + duration-gated disentanglement + RK2 PM diffusion."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 48,
                 num_diffusion_layers: int = 2, num_classes: int = 10,
                 dropout: float = 0.1, bidir: bool = False):
        super().__init__()
        self.bidir = bool(bidir)
        self.last_aux_loss = None
        self.edge_disentangle = nn.Sequential(
            nn.Linear(in_edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.dur_gate = nn.Linear(1, hidden_dim)
        self.node_proj = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.edge_to_node_fuse = nn.Linear(2 * hidden_dim, hidden_dim)
        self.diffusion_layers = nn.ModuleList([
            PeronaMalikDiffusionConv(hidden_dim, k_param=1.0, tau=0.5, dropout=dropout)
            for _ in range(num_diffusion_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def _stat_decorr_loss(self, e_dis: torch.Tensor) -> torch.Tensor:
        if e_dis.size(0) < 4:
            return e_dis.new_zeros(())
        z = e_dis.float()
        z = z - z.mean(dim=0, keepdim=True)
        std = z.std(dim=0, keepdim=True).clamp(min=1e-4)
        zn = z / std
        corr = (zn.t() @ zn) / max(1, zn.size(0) - 1)
        eye = torch.eye(corr.size(0), device=corr.device, dtype=corr.dtype)
        return ((corr * (1.0 - eye)) ** 2).mean()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            self.last_aux_loss = None
            return x.new_zeros(0, self.classifier[-1].out_features)
        e_stat = self.edge_disentangle(edge_attr)
        e_dis = e_stat * torch.sigmoid(self.dur_gate(edge_attr[:, 4:5]))
        if self.training:
            self.last_aux_loss = 0.05 * self._stat_decorr_loss(e_stat)
        else:
            self.last_aux_loss = None
        h = self.node_proj(x)
        agg_e = scatter(e_dis, edge_index[1], dim=0, dim_size=x.size(0), reduce="mean")
        h = F.relu(self.edge_to_node_fuse(torch.cat([h, agg_e], dim=-1)))
        for diff in self.diffusion_layers:
            h = diff(h, edge_index)
        u, v = edge_index[0], edge_index[1]
        z_uv = torch.cat([h[u], h[v], e_dis], dim=-1)
        return self.classifier(z_uv)
