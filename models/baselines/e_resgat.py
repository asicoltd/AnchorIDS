"""
Paper-faithful implementation of
    Chang & Branco, "Graph-based Solutions with Residuals for Intrusion Detection:
    the Modified E-GraphSAGE and E-ResGAT Algorithms", arXiv:2111.13597 (2021).

Contents
--------
§3.1  Graph construction   (bipartite + virtual-node augmentation; line graph)
§3.2  Modified E-GraphSAGE (edge classification, residual at readout)
§3.3  E-ResGAT             (node classification on line graph, 6-head GAT with residuals)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


def build_bipartite_graph(
    src_ids: torch.Tensor,
    dst_ids: torch.Tensor,
    num_src: int,
    num_dst: int,
    replace_prob: float = 0.5,
    generator: torch.Generator = None,
):
    """Build a bipartite edge_index with virtual-node augmentation (paper §3.1)."""
    if generator is None:
        generator = torch.Generator()

    src, dst = src_ids.clone(), dst_ids.clone()
    num_src_aug, num_dst_aug = num_src, num_dst

    if num_src < num_dst:
        n_virt = num_dst - num_src
        num_src_aug = num_dst
        mask = torch.rand(src.size(0), generator=generator) < replace_prob
        k = int(mask.sum().item())
        if k > 0:
            src[mask] = num_src + torch.randint(0, n_virt, (k,), generator=generator)
    elif num_src > num_dst:
        n_virt = num_src - num_dst
        num_dst_aug = num_src
        mask = torch.rand(dst.size(0), generator=generator) < replace_prob
        k = int(mask.sum().item())
        if k > 0:
            dst[mask] = num_dst + torch.randint(0, n_virt, (k,), generator=generator)

    edge_index = torch.stack([src, dst + num_src_aug], dim=0)
    return edge_index, num_src_aug, num_dst_aug


def build_line_graph(edge_index: torch.Tensor) -> torch.Tensor:
    """Build the line graph G'(V', E') with V' = E (paper §3.1, Fig. 1)."""
    src_np = edge_index[0].tolist()
    dst_np = edge_index[1].tolist()
    E = len(src_np)

    incident = {}
    for i in range(E):
        incident.setdefault(src_np[i], []).append(i)
        incident.setdefault(dst_np[i], []).append(i)

    ls, ld = [], []
    for _, edges in incident.items():
        m = len(edges)
        if m < 2:
            continue
        for a in range(m):
            for b in range(a + 1, m):
                i, j = edges[a], edges[b]
                ls += [i, j]
                ld += [j, i]

    if not ls:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([ls, ld], dtype=torch.long)


def _aggregate_into_nodes(edge_index, edge_attr, num_nodes):
    N, d = num_nodes, edge_attr.size(1)
    agg = torch.zeros(N, d, device=edge_attr.device)
    cnt = torch.zeros(N, device=edge_attr.device)

    agg.index_add_(0, edge_index[0], edge_attr)
    agg.index_add_(0, edge_index[1], edge_attr)
    ones = torch.ones(edge_index.size(1), device=edge_attr.device)
    cnt.index_add_(0, edge_index[0], ones)
    cnt.index_add_(0, edge_index[1], ones)
    return agg / cnt.clamp(min=1.0).unsqueeze(-1)


class ModifiedEGraphSAGE(nn.Module):
    """Modified E-GraphSAGE (paper §3.2) with [h_u || h_v || e_uv] residual readout."""

    def __init__(self, in_edge_dim, hidden_dim, num_layers, num_classes, num_src, num_dst):
        super().__init__()
        self.num_src, self.num_dst = num_src, num_dst
        self.num_layers = num_layers
        N = num_src + num_dst
        self.register_buffer("h0", torch.ones(N, in_edge_dim))

        self.layers = nn.ModuleList()
        for k in range(num_layers):
            in_dim = (in_edge_dim if k == 0 else hidden_dim) + in_edge_dim
            self.layers.append(nn.Linear(in_dim, hidden_dim))

        self.classifier = nn.Linear(2 * hidden_dim + in_edge_dim, num_classes)

    def forward(self, edge_index, edge_attr):
        h = self.h0
        N = h.size(0)
        for layer in self.layers:
            h_N = _aggregate_into_nodes(edge_index, edge_attr, N)
            h = F.relu(layer(torch.cat([h, h_N], dim=-1)))
        u, v = edge_index[0], edge_index[1]
        z = torch.cat([h[u], h[v], edge_attr], dim=-1)
        return self.classifier(z)


class EResGATLayer(MessagePassing):
    """
    One E-ResGAT layer (paper §3.3, Eq. 6–8).

        alpha^m_uv = softmax_u( LeakyReLU( a_m [ W^m h_u || W^m h_v ] ) )
        h^k_{N_v}  = ||_{m=1}^M ELU( sum_{u in N_v} alpha^m_uv * W^m h^{k-1}_u )
        h^k_v      = h^k_{N_v} || ( W' e_v )              with W' = identity
    """

    def __init__(self, in_node_dim, heads, out_dim_per_head, dropout=0.0):
        super().__init__(aggr="add", node_dim=0)
        self.heads = heads
        self.out_dim_per_head = out_dim_per_head
        self.dropout = dropout
        self.lin = nn.Linear(in_node_dim, heads * out_dim_per_head, bias=False)
        self.att = nn.Parameter(torch.Tensor(1, heads, 2 * out_dim_per_head))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.att)

    def forward(self, x, edge_index, edge_attr):
        if edge_index.numel() == 0:
            agg = x.new_zeros(x.size(0), self.heads * self.out_dim_per_head)
        else:
            h = self.lin(x).view(-1, self.heads, self.out_dim_per_head)
            agg = self.propagate(edge_index, x=h, size=(x.size(0), x.size(0)))
        agg = F.elu(agg)
        return torch.cat([agg, edge_attr], dim=-1)

    def message(self, x_i, x_j, index, size_i):
        h_cat = torch.cat([x_i, x_j], dim=-1)
        alpha = (h_cat * self.att).sum(-1)
        alpha = F.leaky_relu(alpha, 0.2)
        alpha = softmax(alpha, index, num_nodes=size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return (x_j * alpha.unsqueeze(-1)).view(-1, self.heads * self.out_dim_per_head)


class EResGAT(nn.Module):
    """
    E-ResGAT (paper §3.3).

    Operates on the LINE graph G'(V', E') with V' = E (§3.1).
    Initial node features on the line graph = raw edge features e_v.
    """

    def __init__(
        self,
        in_edge_dim: int = 15,
        out_dim_per_head: int = 8,
        heads: int = 6,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for k in range(num_layers):
            in_dim = in_edge_dim if k == 0 else heads * out_dim_per_head + in_edge_dim
            self.layers.append(
                EResGATLayer(in_dim, heads, out_dim_per_head, dropout)
            )
        self.classifier = nn.Linear(
            heads * out_dim_per_head + in_edge_dim, num_classes
        )

    def forward(self, line_edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        x = edge_attr
        for layer in self.layers:
            x = layer(x, line_edge_index, edge_attr)
        return self.classifier(x)


EResGATConv = EResGATLayer
