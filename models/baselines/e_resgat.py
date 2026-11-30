"""
E-ResGAT (Chang & Branco, 2021)
===============================
6-head ELU Graph Attention Network without dropout, concatenating transformed
original node features at each layer and edge residual features at readout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class EResGATConv(MessagePassing):
    """E-ResGAT attention layer with edge-feature conditioning."""

    def __init__(self, in_node_dim: int, in_edge_dim: int, out_dim: int,
                 heads: int = 6, dropout: float = 0.0, negative_slope: float = 0.2):
        super().__init__(aggr="add", node_dim=0)
        self.heads = heads
        self.out_dim = out_dim
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.lin_node = nn.Linear(in_node_dim, heads * out_dim, bias=False)
        self.lin_edge = nn.Linear(in_edge_dim, heads * out_dim, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, 3 * out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_node.weight)
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(x.size(0), self.heads * self.out_dim)
        h_node = self.lin_node(x).view(-1, self.heads, self.out_dim)
        return self.propagate(edge_index, h=h_node, edge_attr=edge_attr, size=(x.size(0), x.size(0)))

    def message(self, h_i: torch.Tensor, h_j: torch.Tensor, edge_attr: torch.Tensor,
                index: torch.Tensor, size_i: int) -> torch.Tensor:
        e_proj = self.lin_edge(edge_attr).view(-1, self.heads, self.out_dim)
        h_cat = torch.cat([h_i, h_j, e_proj], dim=-1)
        alpha = (h_cat * self.att).sum(dim=-1)
        alpha = F.leaky_relu(alpha, self.negative_slope)
        alpha = softmax(alpha, index, num_nodes=size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        msg = (h_j + e_proj) * alpha.unsqueeze(-1)
        return msg.view(-1, self.heads * self.out_dim)


class EResGAT(nn.Module):
    """E-ResGAT: 6-head ELU GAT, no dropout, per-layer node residual + edge_res readout."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 48,
                 heads: int = 6, num_layers: int = 2, num_classes: int = 10,
                 dropout: float = 0.0, bidir: bool = False):
        super().__init__()
        self.bidir = bool(bidir)
        self.dropout = dropout
        self.node_init = nn.Sequential(
            nn.Linear(in_node_dim, hidden_dim),
            nn.ELU(),
        )
        self.node_res_proj = nn.Linear(in_node_dim, hidden_dim)
        self.convs = nn.ModuleList([
            EResGATConv(hidden_dim, in_edge_dim, hidden_dim // heads, heads=heads, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.layer_res_fuse = nn.ModuleList([
            nn.Linear(2 * hidden_dim, hidden_dim)
            for _ in range(num_layers)
        ])
        self.edge_res = nn.Linear(in_edge_dim, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.classifier[-1].out_features)
        h = self.node_init(x)
        h_orig = self.node_res_proj(x)
        for conv, fuse in zip(self.convs, self.layer_res_fuse):
            h_attn = F.elu(conv(h, edge_index, edge_attr))
            h = F.elu(fuse(torch.cat([h_attn, h_orig], dim=-1)))
        u, v = edge_index[0], edge_index[1]
        e_res = F.elu(self.edge_res(edge_attr))
        z_uv = torch.cat([h[u], h[v], e_res], dim=-1)
        return self.classifier(z_uv)
