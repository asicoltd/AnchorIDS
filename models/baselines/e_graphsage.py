"""
E-GraphSAGE (Lo et al., IEEE/IFIP NOMS 2022)
============================================
Edge-conditioned GraphSAGE using mean neighborhood aggregation, ReLU, and
endpoint concatenation readout z_uv = [h_u^K || h_v^K].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


def _mp_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor = None, bidir: bool = False):
    if bidir and edge_index.numel() > 0 and edge_index.size(1) > 0:
        ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        ea = torch.cat([edge_attr, edge_attr], dim=0) if edge_attr is not None else None
        return ei, ea
    return edge_index, edge_attr


class EGraphSAGELayer(MessagePassing):
    """Edge-conditioned GraphSAGE layer with aggr='mean' and F.relu."""

    def __init__(self, in_node: int, in_edge: int, out_dim: int):
        super().__init__(aggr="mean")
        self.W_edge = nn.Linear(in_node + in_edge, out_dim, bias=False)
        self.W_self = nn.Linear(in_node + out_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            agg = x.new_zeros(x.size(0), self.W_edge.out_features)
        else:
            agg = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        return F.relu(self.W_self(torch.cat([x, agg], dim=-1)))

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor):
        return self.W_edge(torch.cat([x_j, edge_attr], dim=-1))


class EGraphSAGE(nn.Module):
    """E-GraphSAGE: 2-layer mean-aggr GraphSAGE with [h_u || h_v] readout."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 64,
                 num_layers: int = 2, num_classes: int = 10, dropout: float = 0.15,
                 bidir: bool = True):
        super().__init__()
        self.bidir = bool(bidir)
        self.layers = nn.ModuleList([
            EGraphSAGELayer(in_node_dim if i == 0 else hidden_dim, in_edge_dim, hidden_dim)
            for i in range(num_layers)
        ])
        self.dropout = dropout
        self.edge_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.edge_head[-1].out_features)
        ei_mp, ea_mp = _mp_edges(edge_index, edge_attr, self.bidir)
        h = x
        for layer in self.layers:
            h = F.dropout(layer(h, ei_mp, ea_mp), p=self.dropout, training=self.training)
        feats = torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1)
        return self.edge_head(feats)
