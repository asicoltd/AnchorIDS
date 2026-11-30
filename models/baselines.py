"""
baselines.py
============
Reference graph and tabular IDS baseline implementations:
  1. Edge-MLP
  2. Edge-GATv2
  3. E-GraphSAGE
  4. E-GraphSAGE++
  5. E-ResGAT
  6. FeCoGraph
  7. TGN-IDS
  8. 3D-IDS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, GATv2Conv, GCNConv
from torch_geometric.utils import scatter, softmax


ALL_BASELINE_NAMES = [
    "Edge-MLP",
    "Edge-GATv2",
    "E-GraphSAGE",
    "E-GraphSAGE++",
    "E-ResGAT",
    "FeCoGraph",
    "TGN-IDS",
    "3D-IDS",
]


def _mp_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor = None, bidir: bool = False):
    """Build directed (default) or bipartite undirected (bidir=True) edges for MP only."""
    if bidir and edge_index.numel() > 0 and edge_index.size(1) > 0:
        ei = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        ea = torch.cat([edge_attr, edge_attr], dim=0) if edge_attr is not None else None
        return ei, ea
    return edge_index, edge_attr


# ---------------------------------------------------------------------------
# 1. Edge-MLP
# ---------------------------------------------------------------------------
class EdgeMLP(nn.Module):
    """Tabular Edge-MLP baseline with zero graph message passing."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 128,
                 num_classes: int = 10, dropout: float = 0.15, bidir: bool = False):
        super().__init__()
        self.bidir = False
        in_d = 2 * in_node_dim + in_edge_dim
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.net[-1].out_features)
        feats = torch.cat([x[edge_index[0]], x[edge_index[1]], edge_attr], dim=-1)
        return self.net(feats)


# ---------------------------------------------------------------------------
# 2. Edge-GATv2 (directed MP)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 3. E-GraphSAGE (Lo et al. 2022, mean-aggr edge message passing)
# ---------------------------------------------------------------------------
class EGraphSAGELayer(MessagePassing):
    """Edge-conditioned GraphSAGE layer with aggr='mean' and F.relu (no LayerNorm)."""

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
    """E-GraphSAGE baseline: F.relu, no LayerNorm, no node residual, z_uv=[h_u||h_v]."""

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
        # Eq. 4 readout: z_uv = [h_u^K || h_v^K] (no e_uv residual in original E-GraphSAGE)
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


# ---------------------------------------------------------------------------
# 4. E-GraphSAGE++ (per-hop edge-updated GraphSAGE)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# 5. E-ResGAT (directed GAT + edge residual readout)
# ---------------------------------------------------------------------------
class EResGATConv(MessagePassing):
    """E-ResGAT attention layer with edge-feature conditioning and empty-edge guard.
    Keeps unscaled attention (no /sqrt(d)), no LayerNorm, no additive node residual."""

    def __init__(self, in_node_dim: int, in_edge_dim: int, out_dim: int,
                 heads: int = 4, dropout: float = 0.1, negative_slope: float = 0.2):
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
    """E-ResGAT (Chang & Branco 2021): 6-head ELU GAT, no dropout, per-layer node residual + edge_res readout."""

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


# ---------------------------------------------------------------------------
# 6. FeCoGraph (GRACE 2-layer GCN + projection head + contrastive loss)
# ---------------------------------------------------------------------------
class FeCoGraph(nn.Module):
    """FeCoGraph (GRACE-style 2-layer GCN with edge-augmented node features, projection head, and contrastive loss)."""

    def __init__(self, in_node_dim: int = 8, in_edge_dim: int = 15, hidden_dim: int = 48,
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
            nn.Linear(hidden_dim, hidden_dim),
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

    def _grace_loss(self, z1: torch.Tensor, z2: torch.Tensor, max_nodes: int = 512) -> torch.Tensor:
        if z1.size(0) < 2:
            return z1.new_zeros(())
        if z1.size(0) > max_nodes:
            idx = torch.randperm(z1.size(0), device=z1.device)[:max_nodes]
            z1, z2 = z1[idx], z2[idx]
        p1 = F.normalize(self.proj(z1.float()), dim=-1)
        p2 = F.normalize(self.proj(z2.float()), dim=-1)
        sim12 = (p1 @ p2.t()) / self.tau
        labels = torch.arange(p1.size(0), device=p1.device)
        return 0.5 * (F.cross_entropy(sim12, labels) + F.cross_entropy(sim12.t(), labels))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, **kwargs):
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            self.last_aux_loss = None
            return x.new_zeros(0, self.edge_head[-1].out_features)
        agg_ea = scatter(edge_attr, edge_index[1], dim=0, dim_size=x.size(0), reduce="mean")
        x_in = torch.cat([x, agg_ea], dim=-1)
        h2 = self._encode(x_in, edge_index)
        if self.training:
            x_aug = F.dropout(x_in, p=0.2, training=True)
            h2_aug = self._encode(x_aug, edge_index)
            self.last_aux_loss = 0.1 * self._grace_loss(h2, h2_aug)
        else:
            self.last_aux_loss = None
        u, v = edge_index[0], edge_index[1]
        edge_feats = torch.cat([h2[u], h2[v], edge_attr], dim=-1)
        return self.edge_head(edge_feats)


# ---------------------------------------------------------------------------
# 7. TGN-IDS (sinusoidal duration-encoded spatial GNN baseline)
# ---------------------------------------------------------------------------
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
    """Spatial message-passing layer over time-encoded edge features (ReLU, no LayerNorm)."""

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
    """TGN-IDS: Sinusoidal duration encoding (edge_attr[:, 4]) + GRUCell node memory + spatial message passing."""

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

        # Causal node memory update from incoming temporal messages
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


# ---------------------------------------------------------------------------
# 8. 3D-IDS (Statistical + Representational Disentanglement & RK2 PM Diffusion)
# ---------------------------------------------------------------------------
class PeronaMalikDiffusionConv(MessagePassing):
    """Continuous Perona-Malik anisotropic diffusion (Eqs. 16-17, sigma(r)=exp(-|r|)) integrated with RK2."""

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
    """3D-IDS: Statistical decorrelation + duration-gated representational disentanglement + RK2 PM diffusion."""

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
        # Duration-aware representational disentanglement gate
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


def create_baseline_model(model_name: str, num_classes: int, in_node_dim: int = 8,
                             in_edge_dim: int = 15, bidir: bool = None) -> nn.Module:
    if model_name == "Edge-MLP":
        return EdgeMLP(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=128, num_classes=num_classes)
    elif model_name == "Edge-GATv2":
        return EdgeGATv2(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=64, heads=4, num_layers=2, num_classes=num_classes, bidir=(False if bidir is None else bidir))
    elif model_name == "E-GraphSAGE":
        return EGraphSAGE(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=64, num_layers=2, num_classes=num_classes, bidir=(True if bidir is None else bidir))
    elif model_name == "E-GraphSAGE++":
        return EGraphSAGEPlusPlus(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=48, num_layers=2, num_classes=num_classes)
    elif model_name == "E-ResGAT":
        return EResGAT(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=48, heads=6, num_layers=2, num_classes=num_classes)
    elif model_name == "FeCoGraph":
        return FeCoGraph(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=48, num_classes=num_classes)
    elif model_name == "TGN-IDS":
        return TGN_IDS(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=48, num_classes=num_classes, temporal_dim=16, num_layers=2)
    elif model_name == "3D-IDS":
        return ThreeD_IDS(in_node_dim=in_node_dim, in_edge_dim=in_edge_dim, hidden_dim=48, num_diffusion_layers=2, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown baseline name: {model_name}")
