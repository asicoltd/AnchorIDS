"""
E-GraphSAGE++ (Musharraf et al., SES 2025)
==========================================
Dual node-and-edge updating GraphSAGE: updates edge representations via
e_{uv}^{(l+1)} = MLP([h_u^{(l)} || h_v^{(l)} || e_{uv}^{(l)}]) alongside
composite neighborhood aggregation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class EGraphSAGEPlusPlusConv(MessagePassing):
    def __init__(self, in_node_dim: int, in_edge_dim: int, out_node_dim: int,
                 out_edge_dim: int, dropout: float = 0.1):
        super().__init__(aggr="mean")
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * in_node_dim + in_edge_dim, out_edge_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_edge_dim, out_edge_dim),
        )
        self.msg_lin = nn.Linear(in_node_dim + out_edge_dim, out_node_dim)
        self.self_lin = nn.Linear(in_node_dim + out_node_dim, out_node_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x, edge_attr
        u, v = edge_index[0], edge_index[1]
        edge_cat = torch.cat([x[u], x[v], edge_attr], dim=-1)
        new_edge_attr = F.relu(self.edge_mlp(edge_cat))
        aggr_out = self.propagate(edge_index, x=x, edge_attr=new_edge_attr)
        new_x = F.relu(self.self_lin(torch.cat([x, aggr_out], dim=-1)))
        new_x = F.dropout(new_x, p=self.dropout, training=self.training)
        return new_x, new_edge_attr

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return F.relu(self.msg_lin(torch.cat([x_j, edge_attr], dim=-1)))


class EGraphSAGEPlusPlus(nn.Module):
    """Per-hop edge-updated GraphSAGE baseline (directed, ReLU, no LayerNorm)."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 48,
                 num_layers: int = 2, num_classes: int = 10, dropout: float = 0.1,
                 bidir: bool = False):
        super().__init__()
        self.bidir = bool(bidir)
        self.node_proj = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(in_edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList([
            EGraphSAGEPlusPlusConv(hidden_dim, hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.classifier[-1].out_features)
        h = self.node_proj(x)
        e = self.edge_proj(edge_attr)
        for layer in self.layers:
            h, e = layer(h, edge_index, e)
        u, v = edge_index[0], edge_index[1]
        z_uv = torch.cat([h[u], h[v], e], dim=-1)
        return self.classifier(z_uv)
