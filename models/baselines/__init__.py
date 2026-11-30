"""Per-paper baseline model package."""

import torch.nn as nn

from .edge_mlp import EdgeMLP
from .edge_gatv2 import EdgeGATv2
from .e_graphsage import EGraphSAGE, EGraphSAGELayer
from .e_graphsage_pp import EGraphSAGEPlusPlus, EGraphSAGEPlusPlusConv
from .e_resgat import EResGAT, EResGATConv
from .fecograph import FeCoGraph
from .tgn_ids import TGN_IDS, TemporalEncoding, TGNSpatialConv
from .threed_ids import ThreeD_IDS, PeronaMalikDiffusionConv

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


__all__ = [
    "ALL_BASELINE_NAMES",
    "create_baseline_model",
    "EdgeMLP",
    "EdgeGATv2",
    "EGraphSAGE",
    "EGraphSAGELayer",
    "EGraphSAGEPlusPlus",
    "EGraphSAGEPlusPlusConv",
    "EResGAT",
    "EResGATConv",
    "FeCoGraph",
    "TGN_IDS",
    "TemporalEncoding",
    "TGNSpatialConv",
    "ThreeD_IDS",
    "PeronaMalikDiffusionConv",
]
