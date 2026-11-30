"""
Edge-GATv2: Dynamic Graph Attention Flow Baseline
=================================================
Adapts GATv2Conv (Brody et al., ICLR 2022) with edge attributes and endpoint
concatenation readout [h_u || h_v || edge_attr].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv


def _mp_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor = None, bidir: bool = False):
    if bidir and edge_index.numel() > 0 and edge_index.size(1) > 0:
        ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        ea = torch.cat([edge_attr, edge_attr], dim=0) if edge_attr is not None else None
        return ei, ea
    return edge_index, edge_attr


class EdgeGATv2(nn.Module):
    """Edge-GATv2 baseline on directed edge_index."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 64,
                 heads: int = 4, num_layers: int = 2, num_classes: int = 10,
                 dropout: float = 0.15, bidir: bool = False):
        super().__init__()
        self.bidir = bool(bidir)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(num_layers):
            in_c = in_node_dim if i == 0 else hidden_dim
            self.convs.append(
                GATv2Conv(
                    in_c, hidden_dim // heads, heads=heads, edge_dim=in_edge_dim,
                    concat=True, dropout=dropout,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.dropout = dropout
        self.edge_head = nn.Sequential(
            nn.Linear(2 * hidden_dim + in_edge_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        h = x
        has_edges = (edge_index.numel() > 0 and edge_index.size(1) > 0)
        ei_mp, ea_mp = _mp_edges(edge_index, edge_attr, self.bidir)
        for conv, norm in zip(self.convs, self.norms):
            h_res = h
            h = conv(h, ei_mp, edge_attr=ea_mp) if has_edges else h.new_zeros(h.size(0), norm.normalized_shape[0])
            if h_res.shape == h.shape:
                h = h + h_res
            h = F.dropout(F.gelu(norm(h)), p=self.dropout, training=self.training)
        if not has_edges:
            return h.new_zeros(0, self.edge_head[-1].out_features)
        feats = torch.cat([h[edge_index[0]], h[edge_index[1]], edge_attr], dim=-1)
        return self.edge_head(feats)
