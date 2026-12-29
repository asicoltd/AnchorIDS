"""
AnchorIDS: Strict <5K Spatio-Temporal Graph IDS
===================================================
Canonical Standalone Implementation of AnchorIDS.

Model Properties:
  - Spatial Encoder: Degree-Scaled Dynamic GAT (1 layer, 1 head, head_dim=12, hidden_dim=22)
  - Flow Aggregator: Grouped Flow Pooling (num_groups=1, 2*22 + 18 = 62 -> 22)
  - Flow Modulation: CompactMFC_FiLM (film_hidden_dim=8, proto_dim=4)
  - Temporal Adapter: MeanMaxTemporalAdapter ([g_mean, g_attn] 44 -> d_h=6 GRUCell)
  - Classifier Head: HingeMultiProtoBenignHead (K_b=3, hinge_cos <= 0.35, learnable tau=0.10)
  - Total Parameters: 4,693 (C=5), 4,803 (C=10), 4,869 (C=13), 4,913 (C=15) — strictly <5,000
  - 5-Dataset x 3-Seed Mean Macro-F1: 73.09% (96.90% Acc, 8.01% FAR)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter, softmax
from torch_geometric.nn import MessagePassing


def precompute_edge_descriptors(
    raw_edge_attr: torch.Tensor,
    f89_mode: str = "ttl",
    assume_normalized: bool = None,
):
    """
    Precompute NetFlow multi-scale flow characteristics (MFC) from raw edge features.

    Transforms 15 raw NetFlow fields into:
      1. static_desc (15-dim tensor): rate, duration, packet boundary, TTL/port, window, and flag features
      2. proto_idx (long tensor): protocol categorical index (0-7)
      3. norm_edge (15-dim tensor): log1p-clamped normalized edge features

    Args:
      f89_mode: Normalization for raw indices 8 and 9 when unnormalized:
        - "ttl" (default): (clamp(f, 0) / 255.0).clamp(max=1.0). Matches 0ac0198,
          284c58b, and the 73.09% run (MC-STGAT-IDS-V14/models/anchorids.py).
        - "port": (log1p(clamp(f, 0)) / 11.1).clamp(max=1.0) for raw 0..65535 ports.
      assume_normalized: Optional override for the [0, 1] passthrough guard.
        When None, preserves the historical check (f.numel() > 0 and f.max() <= 1.0).
        Pass False for small raw-TTL batches where max TTL could be <= 1.
    """
    if f89_mode not in ("ttl", "port"):
        raise ValueError(f"Unsupported f89_mode={f89_mode!r}; expected 'ttl' or 'port'.")
    in_pkts = torch.clamp(raw_edge_attr[:, 0], min=0.0)
    out_pkts = torch.clamp(raw_edge_attr[:, 1], min=0.0)
    in_bytes = torch.clamp(raw_edge_attr[:, 2], min=0.0)
    out_bytes = torch.clamp(raw_edge_attr[:, 3], min=0.0)
    tau = torch.clamp(raw_edge_attr[:, 4], min=1e-5)

    min_ip_len = torch.clamp(raw_edge_attr[:, 5], min=0.0)
    max_ip_len = torch.clamp(raw_edge_attr[:, 6], min=0.0)
    pkt_size = torch.clamp(raw_edge_attr[:, 7], min=0.0)
    win_in = torch.clamp(raw_edge_attr[:, 10], min=0.0)
    win_out = torch.clamp(raw_edge_attr[:, 11], min=0.0)
    c_flags = torch.clamp(raw_edge_attr[:, 12], min=0.0, max=63.0)
    s_flags = torch.clamp(raw_edge_attr[:, 13], min=0.0, max=63.0)

    proto_raw = raw_edge_attr[:, 14].long()
    proto_idx = torch.zeros_like(proto_raw, dtype=torch.long)
    proto_idx = torch.where(proto_raw == 1, torch.tensor(1, device=raw_edge_attr.device), proto_idx)
    proto_idx = torch.where(proto_raw == 6, torch.tensor(2, device=raw_edge_attr.device), proto_idx)
    proto_idx = torch.where(proto_raw == 17, torch.tensor(3, device=raw_edge_attr.device), proto_idx)
    proto_idx = torch.where(proto_raw == 47, torch.tensor(4, device=raw_edge_attr.device), proto_idx)
    proto_idx = torch.where(proto_raw == 50, torch.tensor(5, device=raw_edge_attr.device), proto_idx)
    proto_idx = torch.where(proto_raw == 51, torch.tensor(6, device=raw_edge_attr.device), proto_idx)
    proto_idx = torch.where(proto_raw > 51, torch.tensor(7, device=raw_edge_attr.device), proto_idx)

    in_pkt_rate = torch.log1p(in_pkts / tau)
    out_pkt_rate = torch.log1p(out_pkts / tau)
    in_byte_rate = torch.log1p(in_bytes / tau)
    out_byte_rate = torch.log1p(out_bytes / tau)

    rate_features = torch.stack([in_pkt_rate, out_pkt_rate, in_byte_rate, out_byte_rate, pkt_size], dim=-1)
    dur_features = torch.stack([tau, torch.log1p(tau)], dim=-1)
    pkt_bound_features = torch.stack([torch.log1p(min_ip_len), torch.log1p(max_ip_len)], dim=-1)
    
    # Feature 8 & 9: Pre-normalized [0, 1] passthrough, raw TTL (/255), or explicit raw ports (log1p/11.1)
    f8 = torch.clamp(raw_edge_attr[:, 8], min=0.0)
    f9 = torch.clamp(raw_edge_attr[:, 9], min=0.0)
    f8_is_norm = (f8.numel() == 0 or bool(f8.max() <= 1.0)) if assume_normalized is None else assume_normalized
    f9_is_norm = (f9.numel() == 0 or bool(f9.max() <= 1.0)) if assume_normalized is None else assume_normalized
    if f89_mode == "port":
        feat_8_norm = f8 if f8_is_norm else (torch.log1p(f8) / 11.1).clamp(max=1.0)
        feat_9_norm = f9 if f9_is_norm else (torch.log1p(f9) / 11.1).clamp(max=1.0)
    else:
        feat_8_norm = f8 if f8_is_norm else (f8 / 255.0).clamp(max=1.0)
        feat_9_norm = f9 if f9_is_norm else (f9 / 255.0).clamp(max=1.0)
    ttl_or_port_features = torch.stack([feat_8_norm, feat_9_norm], dim=-1)

    win_features = torch.stack([torch.log1p(win_in) / 10.0, torch.log1p(win_out) / 10.0], dim=-1)
    flag_features = torch.stack([torch.log1p(c_flags) / 6.0, torch.log1p(s_flags) / 6.0], dim=-1)

    static_desc = torch.cat([dur_features, rate_features, pkt_bound_features, ttl_or_port_features, win_features, flag_features], dim=-1)
    norm_edge = torch.log1p(torch.clamp(raw_edge_attr, min=0.0))
    return static_desc, proto_idx, norm_edge


class DegreeScaledGATConv(MessagePassing):
    """
    Degree-Scaled Graph Attention Convolution with edge-feature integration.
    Scales attention outputs by log(1 + degree) to prevent hub over-smoothing.
    """
    def __init__(self, in_channels: int, out_channels: int, heads: int = 1,
                 concat: bool = True, edge_dim: int = 15, avg_deg: float = 5.0,
                 dropout: float = 0.1):
        super().__init__(aggr='add', node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.concat = concat
        self.edge_dim = edge_dim
        self.avg_deg = avg_deg
        self.dropout = dropout

        self.lin_src = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_dst = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.lin_edge = nn.Linear(edge_dim, heads * out_channels, bias=False)

        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_edge = nn.Parameter(torch.empty(1, heads, out_channels))

        self.lin_self = nn.Linear(in_channels, heads * out_channels if concat else out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_uniform_(self.lin_src.weight, gain=gain)
        nn.init.xavier_uniform_(self.lin_dst.weight, gain=gain)
        nn.init.xavier_uniform_(self.lin_edge.weight, gain=gain)
        nn.init.xavier_uniform_(self.att_src, gain=gain)
        nn.init.xavier_uniform_(self.att_dst, gain=gain)
        nn.init.xavier_uniform_(self.att_edge, gain=gain)
        nn.init.xavier_uniform_(self.lin_self.weight, gain=gain)
        if self.lin_self.bias is not None:
            nn.init.zeros_(self.lin_self.bias)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor = None) -> torch.Tensor:
        H, C = self.heads, self.out_channels
        h_self = self.lin_self(x)

        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return h_self

        h_src = self.lin_src(x).view(-1, H, C)
        h_dst = self.lin_dst(x).view(-1, H, C)
        deg_in = scatter(torch.ones(edge_index.size(1), device=x.device),
                        edge_index[1], dim=0, dim_size=x.size(0), reduce='sum')
        deg_out = scatter(torch.ones(edge_index.size(1), device=x.device),
                         edge_index[0], dim=0, dim_size=x.size(0), reduce='sum')
        deg = deg_in + deg_out
        deg_scale = (math.log(self.avg_deg + 1.0) / (torch.log(deg + 1.0) + 1e-12)).clamp(min=0.5, max=2.0).unsqueeze(-1)

        out = self.propagate(edge_index, h_src=h_src, h_dst=h_dst, edge_attr=edge_attr, size=None)
        if self.concat:
            out = out.view(-1, H * C) * deg_scale
        else:
            out = out.mean(dim=1) * deg_scale
        return out + h_self

    def message(self, h_src_j: torch.Tensor, h_dst_i: torch.Tensor,
                edge_attr: torch.Tensor, index: torch.Tensor, ptr=None,
                size_i: int = None) -> torch.Tensor:
        H, C = self.heads, self.out_channels
        e_proj = self.lin_edge(edge_attr).view(-1, H, C)
        alpha = (h_src_j * self.att_src + h_dst_i * self.att_dst + e_proj * self.att_edge).sum(dim=-1) / math.sqrt(C)
        alpha = F.leaky_relu(alpha, 0.2)
        alpha = softmax(alpha, index)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return (h_src_j + e_proj) * alpha.unsqueeze(-1)


class FlexibleDegreeScaledGATEncoder(nn.Module):
    """Spatio-Structural Graph Encoder using Degree-Scaled GAT."""
    def __init__(self, in_dim: int = 8, hidden_dim: int = 42, heads: int = 1,
                 layers: int = 1, head_dim: int = 24, edge_dim: int = 15,
                 avg_deg: float = 5.0, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.projs = nn.ModuleList()
        self.dropout = dropout

        for i in range(layers):
            c_in = in_dim if i == 0 else hidden_dim
            c_out = (hidden_dim // heads) if head_dim is None else head_dim
            self.layers.append(DegreeScaledGATConv(c_in, c_out, heads=heads, concat=True,
                                                  edge_dim=edge_dim, avg_deg=avg_deg, dropout=dropout))
            cat_dim = c_out * heads
            if cat_dim != hidden_dim:
                self.projs.append(nn.Linear(cat_dim, hidden_dim))
            else:
                self.projs.append(nn.Identity())
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor = None, batch: torch.Tensor = None):
        h = x
        for conv, proj, norm in zip(self.layers, self.projs, self.norms):
            h_res = h
            h = conv(h, edge_index, edge_attr=edge_attr)
            h = proj(h)
            if h_res.shape[-1] == h.shape[-1]:
                h = h + h_res
            h = norm(h)
            h = F.gelu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        num_graphs = (batch[-1].item() + 1) if (batch.numel() > 0) else 1
        g_pooled = scatter(h.float(), batch, dim=0, dim_size=num_graphs, reduce='mean').to(h.dtype)
        return g_pooled, h


class FlexibleGroupedFlowPooling(nn.Module):
    """Grouped Flow Pooling combining node-to-edge topological flow embeddings with MFC-FiLM."""
    def __init__(self, in_dim: int, out_dim: int, num_groups: int = 1, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_groups = num_groups

        self.in_chunk = in_dim // num_groups
        self.in_rem = in_dim % num_groups
        self.out_chunk = out_dim // num_groups
        self.out_rem = out_dim % num_groups

        self.group_projs = nn.ModuleList()
        for i in range(num_groups):
            cur_in = self.in_chunk + (1 if i < self.in_rem else 0)
            cur_out = self.out_chunk + (1 if i < self.out_rem else 0)
            self.group_projs.append(nn.Sequential(
                nn.Linear(cur_in, cur_out),
                nn.LayerNorm(cur_out),
                nn.GELU(),
                nn.Dropout(dropout)
            ))
        self.fusion = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, node_h, edge_index, edge_attr, batch_nodes=None, mfc_film_module=None, static_desc=None, proto_idx=None):
        src, dst = edge_index[0], edge_index[1]
        norm_edge = edge_attr
        flow_feat = torch.cat([node_h[src], node_h[dst], norm_edge], dim=-1)

        cur = 0
        chunks = []
        for i in range(self.num_groups):
            step = self.in_chunk + (1 if i < self.in_rem else 0)
            chunk = flow_feat[:, cur:cur + step]
            chunks.append(self.group_projs[i](chunk))
            cur += step

        z_flow = torch.cat(chunks, dim=-1)
        z_flow = self.fusion(z_flow)

        if mfc_film_module is not None:
            z_mod, gate = mfc_film_module(z_flow, raw_edge_attr=edge_attr, static_desc=static_desc, proto_idx=proto_idx)
        else:
            z_mod, gate = z_flow, None
        return None, z_mod, gate, z_flow


class CompactMFC_FiLM(nn.Module):
    """Compact Multi-Scale Flow Conditioning FiLM (proto_dim=4, film_hidden_dim=8)."""

    def __init__(self, hidden_dim: int = 22, film_hidden_dim: int = 8, proto_dim: int = 4,
                 scale_bound: float = 0.35, bias_bound: float = 0.75, lambda_film: float = 0.50):
        super().__init__()
        self.scale_bound = scale_bound
        self.bias_bound = bias_bound
        self.lambda_film = lambda_film
        self.proto_embed = nn.Embedding(8, proto_dim)
        self.d_phi = 15 + proto_dim
        self.d_phi_rest = self.d_phi - 2
        self.mlp_phi = nn.Sequential(
            nn.Linear(self.d_phi, film_hidden_dim),
            nn.GELU(),
            nn.Linear(film_hidden_dim, 2 * hidden_dim),
        )
        gate_w = max(film_hidden_dim // 2, 4)
        self.mlp_g = nn.Sequential(
            nn.Linear(self.d_phi_rest, gate_w),
            nn.GELU(),
            nn.Linear(gate_w, 1),
        )

    def forward(self, z_flow: torch.Tensor, raw_edge_attr: torch.Tensor = None,
                static_desc: torch.Tensor = None, proto_idx: torch.Tensor = None):
        if static_desc is None or proto_idx is None:
            if raw_edge_attr is None:
                raise ValueError("Provide either (static_desc, proto_idx) or raw_edge_attr.")
            static_desc, proto_idx, _ = precompute_edge_descriptors(raw_edge_attr)
        p_emb = self.proto_embed(proto_idx.clamp(0, 7))
        phi_e = torch.cat([static_desc, p_emb], dim=-1)
        phi_e_rest = phi_e[:, 2:]
        gamma, beta = self.mlp_phi(phi_e).chunk(2, dim=-1)
        gamma = self.scale_bound * torch.tanh(gamma)
        beta = self.bias_bound * torch.tanh(beta)
        gate = 0.1 + 0.8 * torch.sigmoid(self.mlp_g(phi_e_rest))
        z_film = (1.0 + gamma) * z_flow + beta
        z_mod = (1.0 - self.lambda_film) * z_flow + self.lambda_film * (gate * z_film + (1.0 - gate) * z_flow)
        return z_mod, gate


class MeanMaxTemporalAdapter(nn.Module):
    """Macro-snapshot causal GRU temporal adapter taking [g_mean, g_attn] (2*d -> d_h -> d).

    Uses batched nn.GRUCell matching commit 284c58bf6c0d, MC-STGAT-IDS-V15/models/anchorids_v15.py,
    and all 20 saved checkpoints (weight_ih, weight_hh, bias_ih, bias_hh keys).
    """

    def __init__(self, d: int = 22, d_h: int = 6):
        super().__init__()
        self.d = d
        self.d_h = d_h
        self.gru = nn.GRUCell(2 * d, d_h)
        self.proj = nn.Linear(d_h, d)
        self.residual_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, graph_z: torch.Tensor, h_prev: torch.Tensor = None):
        num_g = graph_z.size(0)
        if h_prev is None or h_prev.size(0) != num_g:
            if h_prev is not None and h_prev.numel() > 0:
                h_prev = h_prev.mean(dim=0, keepdim=True).expand(num_g, self.d_h).contiguous()
            else:
                h_prev = torch.zeros(num_g, self.d_h, device=graph_z.device, dtype=graph_z.dtype)
        if h_prev.device != graph_z.device or h_prev.dtype != graph_z.dtype:
            h_prev = h_prev.to(device=graph_z.device, dtype=graph_z.dtype)
        h_next = self.gru(graph_z, h_prev)
        z_temporal = self.proj(h_next)
        alpha = torch.sigmoid(self.residual_gate)
        return z_temporal, alpha, h_next


class HingeMultiProtoBenignHead(nn.Module):
    """Hyperspherical cosine classifier with K_b Benign sub-prototypes and soft cosine hinge."""

    def __init__(self, hidden_dim: int = 22, num_classes: int = 10, benign_idx: int = 0,
                 kb: int = 3, init_tau: float = 0.10, hinge_cos: float = 0.35,
                 benign_bias: float = 0.0):
        super().__init__()
        if not (0 <= benign_idx < num_classes):
            raise ValueError(f"Invalid benign_idx={benign_idx} for num_classes={num_classes}")
        self.num_classes = num_classes
        self.benign_idx = benign_idx
        self.kb = kb
        self.hinge_cos = hinge_cos
        self.benign_bias = float(benign_bias)
        total_protos = num_classes - 1 + kb
        self.prototypes = nn.Parameter(torch.randn(total_protos, hidden_dim) * 0.05)
        self.log_tau = nn.Parameter(torch.tensor(math.log(init_tau)))

    def forward(self, z: torch.Tensor):
        zn = F.normalize(z.float(), dim=-1)
        pn = F.normalize(self.prototypes.float(), dim=-1)
        tau = self.log_tau.exp().clamp(min=0.02, max=0.5)
        scaled = (zn @ pn.t()) / tau

        logits = scaled[:, : self.num_classes].clone()
        if self.kb > 1:
            benign_cols = torch.cat(
                [scaled[:, self.benign_idx : self.benign_idx + 1], scaled[:, self.num_classes :]],
                dim=-1,
            )
            logits[:, self.benign_idx] = torch.logsumexp(benign_cols, dim=-1)

            benign_p = torch.cat(
                [pn[self.benign_idx : self.benign_idx + 1], pn[self.num_classes :]],
                dim=0,
            )
            gram = benign_p @ benign_p.t()
            eye = torch.eye(self.kb, device=gram.device, dtype=gram.dtype)
            off_diag = gram * (1.0 - eye)
            hinge = F.relu(off_diag - self.hinge_cos) ** 2
            ortho_reg = hinge.sum() / (self.kb * (self.kb - 1))
        else:
            ortho_reg = torch.zeros((), device=z.device, dtype=torch.float32)

        # Opt-in eval-time benign logit shift (default 0.0; only 0ac0198 checkpoints store non-zero values).
        # Note: under autocast('cuda', bfloat16), zn @ pn.t() returns bfloat16 (ULP ~0.03125 at logit ~5.3),
        # so applying benign_bias here matches 0ac0198 exactly (e.g., NF-BoT-IoT s1024 FAR 7.92% vs 11.74% fp32).
        if not self.training and self.benign_bias != 0.0:
            logits[:, self.benign_idx] = logits[:, self.benign_idx] + self.benign_bias
        return logits, ortho_reg


class AnchorIDS(nn.Module):
    """
    AnchorIDS: Strict <5K Spatio-Temporal Graph IDS.

    Architecture:
      - Spatial Encoder: Degree-Scaled Dynamic GAT (1 layer, 1 head, head_dim=12, hidden_dim=22)
      - Flow Aggregator: Grouped Flow Pooling (2*22 + 18 = 62 -> 22) with 3D degree asymmetry
      - Flow Modulation: CompactMFC_FiLM (film_h=8, proto_dim=4)
      - Temporal Adapter: MeanMaxTemporalAdapter (2*22 -> d_h=6 GRUCell)
      - Classifier Head: HingeMultiProtoBenignHead (K_b=3, hinge_cos <= 0.35, learnable tau=0.10)

    Total Parameters: 4,693 (C=5), 4,803 (C=10), 4,869 (C=13), 4,913 (C=15) — strictly <5,000.
    """

    def __init__(self, in_dim: int = 8, edge_dim: int = 15, hidden_dim: int = 22,
                 head_dim: int = 12, film_hidden_dim: int = 8, proto_dim: int = 4,
                 d_h: int = 6, num_classes: int = 10, benign_idx: int = 0,
                 kb: int = 3, init_tau: float = 0.10, benign_bias: float = 0.0,
                 ortho_w: float = 0.005, gate_w: float = 0.02, bidir_gat: bool = True,
                 avg_degree: float = 5.0, dropout: float = 0.05):
        super().__init__()
        if head_dim >= hidden_dim:
            raise ValueError(f"head_dim ({head_dim}) must be strictly < hidden_dim ({hidden_dim})")
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.bidir_gat = bidir_gat
        self.ortho_w = float(ortho_w)
        self.gate_w = float(gate_w)
        self.last_ortho_reg = None

        self.spatial_encoder = FlexibleDegreeScaledGATEncoder(
            in_dim=in_dim, hidden_dim=hidden_dim, heads=1, layers=1,
            head_dim=head_dim, edge_dim=edge_dim, avg_deg=avg_degree, dropout=dropout,
        )
        self.flow_pooling = FlexibleGroupedFlowPooling(
            in_dim=2 * hidden_dim + edge_dim + 3, out_dim=hidden_dim, num_groups=1, dropout=dropout,
        )
        self.mfc_film = CompactMFC_FiLM(
            hidden_dim=hidden_dim, film_hidden_dim=film_hidden_dim, proto_dim=proto_dim,
        )
        self.temp_attn = nn.Linear(hidden_dim, 1, bias=False)
        self.temporal_adapter = MeanMaxTemporalAdapter(d=hidden_dim, d_h=d_h)
        self.classifier = HingeMultiProtoBenignHead(
            hidden_dim=hidden_dim, num_classes=num_classes, benign_idx=benign_idx,
            kb=kb, init_tau=init_tau, benign_bias=benign_bias,
        )

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, x, edge_index, edge_attr, batch_nodes=None, edge_batch=None,
                h_prev=None, static_desc=None, proto_idx=None, num_g=None):
        logits, _, _, _, _ = self.forward_flow(
            x, edge_index, edge_attr, batch_nodes=batch_nodes, edge_batch=edge_batch,
            h_prev=h_prev, static_desc=static_desc, proto_idx=proto_idx, num_g=num_g,
        )
        return logits

    def forward_flow(self, x, edge_index, edge_attr, batch_nodes=None, edge_batch=None,
                     h_prev=None, static_desc=None, proto_idx=None, num_g=None):
        if batch_nodes is None:
            batch_nodes = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if edge_batch is None:
            edge_batch = torch.zeros(edge_attr.size(0), dtype=torch.long, device=x.device)
        if num_g is None:
            num_g = int(edge_batch[-1].item()) + 1 if edge_batch.numel() > 0 else 1

        if self.bidir_gat and edge_index.numel() > 0 and edge_index.size(1) > 0:
            ei_gat = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            ea_gat = torch.cat([edge_attr, edge_attr], dim=0)
        else:
            ei_gat, ea_gat = edge_index, edge_attr

        _, node_h = self.spatial_encoder(x, ei_gat, edge_attr=ea_gat, batch=batch_nodes)
        src, dst = edge_index[0], edge_index[1]
        if edge_index.numel() > 0 and edge_index.size(1) > 0:
            ones = torch.ones(edge_index.size(1), device=x.device, dtype=torch.float32)
            deg_out = scatter(ones, src, dim=0, dim_size=x.size(0), reduce="sum")
            deg_in = scatter(ones, dst, dim=0, dim_size=x.size(0), reduce="sum")
            d_src = torch.log1p(deg_out[src])
            d_dst = torch.log1p(deg_in[dst])
            deg_asym = torch.stack([d_src, d_dst, d_dst - d_src], dim=-1).to(edge_attr.dtype)
        else:
            deg_asym = torch.zeros(edge_attr.size(0), 3, device=x.device, dtype=edge_attr.dtype)

        edge_attr_aug = torch.cat([edge_attr, deg_asym], dim=-1)
        flow_feat = torch.cat([node_h[src], node_h[dst], edge_attr_aug], dim=-1)
        z_flow = self.flow_pooling.fusion(self.flow_pooling.group_projs[0](flow_feat))
        z_mod, gate = self.mfc_film(
            z_flow, raw_edge_attr=edge_attr, static_desc=static_desc, proto_idx=proto_idx
        )

        z_f32 = z_mod.float()
        g_mean = scatter(z_f32, edge_batch, dim=0, dim_size=num_g, reduce="mean")
        attn_w = softmax(self.temp_attn(z_mod).float().squeeze(-1), edge_batch, num_nodes=num_g).unsqueeze(-1)
        g_attn = scatter(attn_w * z_f32, edge_batch, dim=0, dim_size=num_g, reduce="sum")
        graph_z = torch.cat([g_mean, g_attn], dim=-1).to(z_mod.dtype)

        z_temp, alpha, h_next = self.temporal_adapter(graph_z, h_prev=h_prev)
        z_final = (1.0 - alpha) * z_mod + alpha * z_temp[edge_batch]
        logits, ortho_reg = self.classifier(z_final)
        self.last_ortho_reg = ortho_reg
        return logits, z_final, gate, alpha, h_next


