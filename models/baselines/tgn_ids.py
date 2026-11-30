"""
TGN-IDS (Arafah et al., ICCIAA 2026)
====================================
Adapted for 10s flow-level classification: sinusoidal duration encoding
(edge_attr[:, 4]), causal GRUCell node memory state across snapshots, and
spatial GraphSAGE message passing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter


class TemporalEncoding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.register_buffer(
            "div_term",
            torch.exp(torch.arange(0, dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / dim)),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.view(-1, 1).float()
        return torch.cat([torch.sin(t * self.div_term), torch.cos(t * self.div_term)], dim=-1)


class TGNSpatialConv(MessagePassing):
    """Spatial message-passing layer over time-encoded edge features."""

    def __init__(self, in_node_dim: int, in_edge_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__(aggr="mean")
        self.lin_msg = nn.Linear(in_node_dim + in_edge_dim, out_dim)
        self.lin_self = nn.Linear(in_node_dim + out_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x
        aggr = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        out = F.relu(self.lin_self(torch.cat([x, aggr], dim=-1)))
        return F.dropout(out, p=self.dropout, training=self.training)

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return F.relu(self.lin_msg(torch.cat([x_j, edge_attr], dim=-1)))


class TGN_IDS(nn.Module):
    """TGN-IDS: Sinusoidal duration encoding + GRUCell node memory + spatial message passing."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 48,
                 num_classes: int = 10, temporal_dim: int = 16, num_layers: int = 2,
                 dropout: float = 0.1, bidir: bool = False):
        super().__init__()
        self.bidir = bool(bidir)
        self.hidden_dim = hidden_dim
        self.last_h_next = None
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
        self.temporal_enc = TemporalEncoding(temporal_dim)
        self.time_fusion = nn.Linear(hidden_dim + temporal_dim, hidden_dim)
        self.mem_gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.mem_fuse = nn.Linear(2 * hidden_dim, hidden_dim)
        self.convs = nn.ModuleList([
            TGNSpatialConv(hidden_dim, hidden_dim, hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                h_prev: torch.Tensor = None, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.classifier[-1].out_features)
        h = self.node_proj(x)
        e = self.edge_proj(edge_attr)
        t_feat = self.temporal_enc(edge_attr[:, 4])
        e_temp = F.relu(self.time_fusion(torch.cat([e, t_feat], dim=-1)))

        msg_in = scatter(e_temp.float(), edge_index[1], dim=0, dim_size=x.size(0), reduce="mean")
        if h_prev is None or h_prev.numel() == 0:
            mem_init = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=torch.float32)
        else:
            mem_init = h_prev.float().mean(dim=0, keepdim=True).expand(x.size(0), self.hidden_dim).contiguous()
        mem_node = self.mem_gru(msg_in, mem_init).to(h.dtype)
        self.last_h_next = mem_node.mean(dim=0, keepdim=True).detach()
        h = F.relu(self.mem_fuse(torch.cat([h, mem_node], dim=-1)))

        for conv in self.convs:
            h = conv(h, edge_index, e_temp)
        u, v = edge_index[0], edge_index[1]
        z_uv = torch.cat([h[u], h[v], e_temp], dim=-1)
        return self.classifier(z_uv)
