"""
Edge-MLP Baseline for Flow-Level Network Intrusion Detection
============================================================
Standalone multi-layer perceptron operating directly on directed flow/edge
features (with optional endpoint node feature concatenation) for multi-class
network intrusion detection.
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeMLPClassifier(nn.Module):
    """
    Edge-MLP baseline for flow-level intrusion detection.

    By default classifies each edge purely from its flow feature vector `edge_attr`.
    When `use_node_feats=True`, concatenates endpoint node features `[x_src || x_dst || edge_attr]`.
    """

    def __init__(
        self,
        edge_dim: int = 15,
        node_dim: int = 8,
        hidden_dims: Optional[List[int]] = None,
        num_classes: int = 10,
        dropout: float = 0.2,
        use_node_feats: bool = False,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.edge_dim = edge_dim
        self.node_dim = node_dim
        self.num_classes = num_classes
        self.use_node_feats = use_node_feats

        if hidden_dims is None:
            hidden_dims = [128, 64]

        in_dim = edge_dim + (2 * node_dim if use_node_feats else 0)
        layers: List[nn.Module] = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            if use_layernorm:
                layers.append(nn.LayerNorm(h_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)

    def forward(
        self,
        x: Optional[torch.Tensor] = None,
        edge_index: Optional[torch.Tensor] = None,
        edge_attr: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        if edge_attr is None:
            raise ValueError("edge_attr must be provided to EdgeMLPClassifier.forward")
        if edge_attr.size(0) == 0:
            return edge_attr.new_zeros(0, self.num_classes)

        if self.use_node_feats:
            if x is None or edge_index is None:
                raise ValueError("x and edge_index are required when use_node_feats=True")
            src, dst = edge_index[0], edge_index[1]
            feat = torch.cat([x[src], x[dst], edge_attr], dim=-1)
        else:
            feat = edge_attr

        h = self.backbone(feat)
        return self.classifier(h)

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


EdgeMLP = EdgeMLPClassifier
