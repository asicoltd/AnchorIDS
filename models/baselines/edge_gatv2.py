"""
Edge-GATv2: Dynamic Graph Attention (Brody et al., ICLR 2022) for Edge-Level IDS
=================================================================================
Faithful implementation of GATv2 dynamic attention (Eq. 7, Brody et al.,
"How Attentive are Graph Attention Networks?", ICLR 2022) extended with edge
features and edge-level readout for network intrusion detection:

    e_ij^(k) = a^(k)^T LeakyReLU( W_src^(k) h_i + W_dst^(k) h_j + W_edge^(k) e_ij )
    alpha_ij^(k) = softmax_j( e_ij^(k) )
    h_j' = ||_k sigma( sum_{i in N(j)} alpha_ij^(k) (W_v^(k) h_i) )

Applying `a` AFTER LeakyReLU and `W` AFTER concatenation fixes GATv1's static
attention bottleneck so every query node can attend dynamically to any key node.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class GATv2EdgeLayer(MessagePassing):
    """
    Multi-head GATv2 layer (Brody et al., 2022, Eq. 7) with edge-feature conditioning.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        edge_dim: Optional[int] = 15,
        concat: bool = True,
        negative_slope: float = 0.2,
        dropout: float = 0.2,
        bias: bool = True,
    ):
        super().__init__(aggr="add", node_dim=0)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.edge_dim = edge_dim
        self.concat = concat
        self.negative_slope = negative_slope
        self.dropout = dropout

        self.lin_l = nn.Linear(in_channels, heads * out_channels, bias=bias)
        self.lin_r = nn.Linear(in_channels, heads * out_channels, bias=bias)
        self.lin_edge = (
            nn.Linear(edge_dim, heads * out_channels, bias=False)
            if edge_dim is not None
            else None
        )
        self.att = nn.Parameter(torch.empty(1, heads, out_channels))

        out_dim = heads * out_channels if concat else out_channels
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_l.weight)
        nn.init.xavier_uniform_(self.lin_r.weight)
        if self.lin_edge is not None:
            nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.xavier_uniform_(self.att)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        H, C = self.heads, self.out_channels
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            out_dim = H * C if self.concat else C
            out = x.new_zeros(x.size(0), out_dim)
            if self.bias is not None:
                out = out + self.bias
            return out
        x_l = self.lin_l(x).view(-1, H, C)
        x_r = self.lin_r(x).view(-1, H, C)
        edge_emb = (
            self.lin_edge(edge_attr).view(-1, H, C)
            if (self.lin_edge is not None and edge_attr is not None)
            else None
        )

        out = self.propagate(edge_index, x=(x_l, x_r), edge_emb=edge_emb)
        if self.concat:
            out = out.view(-1, H * C)
        else:
            out = out.mean(dim=1)
        if self.bias is not None:
            out = out + self.bias
        return out

    def message(
        self,
        x_j: torch.Tensor,
        x_i: torch.Tensor,
        edge_emb: Optional[torch.Tensor],
        index: torch.Tensor,
        ptr,
        size_i: Optional[int],
    ) -> torch.Tensor:
        # Dynamic attention (Brody et al. Eq. 7): a^T LeakyReLU(W_l x_j + W_r x_i + W_e e_ij)
        att_in = x_j + x_i
        if edge_emb is not None:
            att_in = att_in + edge_emb
        att_in = F.leaky_relu(att_in, negative_slope=self.negative_slope)
        alpha = (att_in * self.att).sum(dim=-1)
        alpha = softmax(alpha, index, ptr, size_i)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        return x_j * alpha.unsqueeze(-1)


class EdgeGATv2Classifier(nn.Module):
    """
    2-layer Edge-GATv2 model for flow-level network intrusion detection.
    Reads out `[h_src || h_dst || edge_attr]` for edge classification.
    """

    def __init__(
        self,
        node_dim: int = 8,
        edge_dim: int = 15,
        hidden_dim: int = 32,
        heads: int = 4,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.dropout = dropout
        self.num_classes = num_classes
        self.convs = nn.ModuleList()

        in_dim = node_dim
        for layer_idx in range(num_layers):
            is_last = layer_idx == num_layers - 1
            out_per_head = hidden_dim if is_last else max(1, hidden_dim // heads)
            concat = not is_last
            self.convs.append(
                GATv2EdgeLayer(
                    in_channels=in_dim,
                    out_channels=out_per_head,
                    heads=heads,
                    edge_dim=edge_dim,
                    concat=concat,
                    dropout=dropout,
                )
            )
            in_dim = heads * out_per_head if concat else out_per_head

        self.classifier = nn.Sequential(
            nn.Linear(2 * in_dim + edge_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if edge_index.numel() == 0 or edge_index.size(1) == 0:
            return x.new_zeros(0, self.num_classes)
        h = x
        for i, conv in enumerate(self.convs):
            h = conv(h, edge_index, edge_attr)
            if i < len(self.convs) - 1:
                h = F.elu(h)
                h = F.dropout(h, p=self.dropout, training=self.training)

        src, dst = edge_index[0], edge_index[1]
        z_edge = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        return self.classifier(z_edge)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


EdgeGATv2 = EdgeGATv2Classifier
