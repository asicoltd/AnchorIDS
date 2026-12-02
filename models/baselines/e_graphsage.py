"""
E-GraphSAGE (Lo et al., IEEE/IFIP NOMS 2022)
============================================
Paper-faithful E-GraphSAGE model (Algorithm 1):
  h_N(v)^k = MEAN( { e_uv : u in N(v) } )
  h_v^k    = ReLU( W^k . [ h_v^{k-1} || h_N(v)^k ] )
with all-ones node initialization (dim = edge_dim) and endpoint concatenation
readout z_uv = [h_u^K || h_v^K].
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


def build_ones_node_features(num_nodes: int, edge_dim: int, device=None) -> torch.Tensor:
    """x_v = {1, ..., 1}, dimension = #edge features (Sec. IV-A.1)."""
    return torch.ones(num_nodes, edge_dim, device=device)


def _mp_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor = None, bidir: bool = False):
    if bidir and edge_index.numel() > 0:
        ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        ea = torch.cat([edge_attr, edge_attr], dim=0) if edge_attr is not None else None
        return ei, ea
    return edge_index, edge_attr


class EGraphSAGELayerPaper(MessagePassing):
    """Single layer per Algorithm 1 Lines 4-5.

        h_N(v)^k = MEAN( { e_uv : u in N(v) } )          (edge features only)
        h_v^k    = ReLU( W^k . [ h_v^{k-1} || h_N(v)^k ] )
    """

    def __init__(self, in_node_dim: int, in_edge_dim: int, out_dim: int):
        super().__init__(aggr="mean")
        self.W = nn.Linear(in_node_dim + in_edge_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            agg = x.new_zeros(x.size(0), edge_attr.size(1))
        else:
            agg = self.propagate(edge_index, edge_attr=edge_attr)
        return F.relu(self.W(torch.cat([x, agg], dim=-1)))

    def message(self, edge_attr: torch.Tensor) -> torch.Tensor:
        return edge_attr  # edge features only


class EGraphSAGEPaper(nn.Module):
    """Edge-classification E-GraphSAGE (Sec. IV-B)."""

    def __init__(
        self,
        edge_dim: int = 15,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.2,
        bidir: bool = True,
    ):
        super().__init__()
        self.edge_dim = int(edge_dim)
        self.bidir = bool(bidir)
        self.dropout = float(dropout)
        self.num_layers = int(num_layers)
        self.layers = nn.ModuleList([
            EGraphSAGELayerPaper(edge_dim if k == 0 else hidden_dim, edge_dim, hidden_dim)
            for k in range(num_layers)
        ])
        self.edge_head = nn.Linear(2 * hidden_dim, num_classes)  # single linear head

    def forward(self, x, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kw) -> torch.Tensor:
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return edge_attr.new_zeros(0, self.edge_head.out_features)
        if x is None or x.size(-1) != edge_attr.size(1):
            n = int(edge_index.max().item()) + 1 if edge_index.numel() else 0
            if x is not None:
                n = max(n, x.size(0))
            x = build_ones_node_features(n, edge_attr.size(1), edge_attr.device)
        ei_mp, ea_mp = _mp_edges(edge_index, edge_attr, self.bidir)
        h = x
        for k, layer in enumerate(self.layers):
            h_next = layer(h, ei_mp, ea_mp)
            if k < self.num_layers - 1 and self.dropout > 0.0:
                h_next = F.dropout(h_next, p=self.dropout, training=self.training)
            h = h_next
        edge_emb = torch.cat([h[edge_index[0]], h[edge_index[1]]], dim=-1)  # [h_u || h_v]
        return self.edge_head(edge_emb)


EGraphSAGELayer = EGraphSAGELayerPaper
EGraphSAGE = EGraphSAGEPaper
