"""
E-GraphSAGE++ (Musharraf et al., Spectrum of Engineering Sciences, 2025)
========================================================================
Paper-faithful E-GraphSAGE++ architecture (§3.C):
  e_uv^(l+1) = MLP([h_u^(l) || h_v^(l) || e_uv^(l)])           (edge update)
  m_uv       = MLP([h_v^(l) || e_uv^(l+1)])                    (edge-aware message)
  h_u^(l+1)  = MLP([h_u^(l) || MEAN_{v in N(u)} m_uv])         (composite agg.)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing


class EGSPPConv(MessagePassing):
    """One E-GraphSAGE++ layer (§3.C.1–2):
        e_uv^(l+1) = MLP([h_u^(l) || h_v^(l) || e_uv^(l)])           (edge update)
        m_uv       = MLP([h_v^(l) || e_uv^(l+1)])                    (edge-aware message)
        h_u^(l+1)  = MLP([h_u^(l) || MEAN_{v∈N(u)} m_uv])            (composite agg.)
    """

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__(aggr="mean")  # mean aggregator (paper §3.B)
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * dim, dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.msg_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU())
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.ReLU(), nn.Dropout(dropout),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, e: torch.Tensor):
        if edge_index.numel() == 0:
            return h, e
        u, v = edge_index[0], edge_index[1]
        e_new = self.edge_mlp(torch.cat([h[u], h[v], e], dim=-1))
        aggr = self.propagate(edge_index, h=h, e=e_new)
        h_new = self.node_mlp(torch.cat([h, aggr], dim=-1))
        return h_new, e_new

    def message(self, h_j: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.msg_mlp(torch.cat([h_j, e], dim=-1))


class EGraphSAGEPlusPlus(nn.Module):
    """Depth-2 (Fig. 2) E-GraphSAGE++ with an edge classifier (§3.C.2)."""

    def __init__(
        self,
        in_node_dim: int = 8,
        in_edge_dim: int = 15,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.node_proj = nn.Linear(in_node_dim, hidden_dim)
        self.edge_proj = nn.Linear(in_edge_dim, hidden_dim)
        self.layers = nn.ModuleList([EGSPPConv(hidden_dim, dropout) for _ in range(num_layers)])
        # z_uv = [h_u || h_v || e_uv]  — classifier head over learned edge embeddings
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        h = F.relu(self.node_proj(x))
        e = F.relu(self.edge_proj(edge_attr))
        for layer in self.layers:
            h, e = layer(h, edge_index, e)
        return h, e

    def classify(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        tgt_src: torch.Tensor,
        tgt_dst: torch.Tensor,
        tgt_e: torch.Tensor,
    ) -> torch.Tensor:
        z = torch.cat([h[tgt_src], h[tgt_dst], e[tgt_e]], dim=-1)
        return self.classifier(z)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.classifier[-1].out_features)
        h, e = self.encode(x, edge_index, edge_attr)
        idx = torch.arange(edge_index.size(1), device=edge_attr.device)
        return self.classify(h, e, edge_index[0], edge_index[1], idx)


EGraphSAGEPlusPlusConv = EGSPPConv
