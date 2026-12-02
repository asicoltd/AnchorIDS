"""Per-paper baseline model package."""

import torch.nn as nn

from .edge_mlp import EdgeMLPClassifier, EdgeMLP
from .edge_gatv2 import GATv2EdgeLayer, EdgeGATv2Classifier, EdgeGATv2
from .e_graphsage import (
    EGraphSAGELayerPaper,
    EGraphSAGEPaper,
    EGraphSAGELayer,
    EGraphSAGE,
)
from .e_graphsage_pp import (
    EGSPPConv,
    EGraphSAGEPlusPlus,
    EGraphSAGEPlusPlusConv,
)
from .e_resgat import (
    ModifiedEGraphSAGE,
    EResGATLayer,
    EResGAT,
    EResGATConv,
    build_bipartite_graph,
    build_line_graph,
)
from .fecograph import (
    FeCoGraph,
    FeCoGraphConfig,
    AdaptiveAugmenter,
    ClientData,
    to_line_graph,
)
from .tgn_ids import TGN_IDS, TemporalEncoding, TGNSpatialConv
from .threed_ids import (
    ThreeD_IDS,
    MultiLayerPMDiffusion,
    PeronaMalikDiffusionConv,
    SMTStatisticalDisentangler,
    RepresentationalDisentangler,
    TwoStageClassifier,
)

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
        return EdgeMLPClassifier(
            edge_dim=in_edge_dim,
            node_dim=in_node_dim,
            hidden_dims=[128, 64],
            num_classes=num_classes,
            dropout=0.2,
            use_node_feats=True,
        )
    elif model_name == "Edge-GATv2":
        return EdgeGATv2Classifier(
            node_dim=in_node_dim,
            edge_dim=in_edge_dim,
            hidden_dim=32,
            heads=4,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.2,
        )
    elif model_name == "E-GraphSAGE":
        return EGraphSAGEPaper(
            edge_dim=in_edge_dim,
            hidden_dim=128,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.2,
            bidir=(True if bidir is None else bidir),
        )
    elif model_name == "E-GraphSAGE++":
        return EGraphSAGEPlusPlus(
            in_node_dim=in_node_dim,
            in_edge_dim=in_edge_dim,
            hidden_dim=64,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.2,
        )
    elif model_name == "E-ResGAT":
        return EResGAT(
            in_edge_dim=in_edge_dim,
            out_dim_per_head=8,
            heads=6,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.2,
        )
    elif model_name == "FeCoGraph":
        cfg = FeCoGraphConfig(
            in_dim=in_edge_dim,
            hidden1=64,
            hidden2=32,
            proj_dim=256,
            num_classes=num_classes,
            dropout=0.2,
        )
        return FeCoGraph(cfg)
    elif model_name == "TGN-IDS":
        return TGN_IDS(
            in_node_dim=in_node_dim,
            in_edge_dim=in_edge_dim,
            hidden_dim=32,
            num_classes=num_classes,
            temporal_dim=16,
        )
    elif model_name == "3D-IDS":
        return ThreeD_IDS(
            edge_dim=in_edge_dim,
            hidden=32,
            num_classes=num_classes,
            rk_order=2,
            use_smt=False,
            l_dis_mode="features",
        )
    else:
        raise ValueError(f"Unknown baseline name: {model_name}")


__all__ = [
    "ALL_BASELINE_NAMES",
    "create_baseline_model",
    "EdgeMLP",
    "EdgeMLPClassifier",
    "EdgeGATv2",
    "EdgeGATv2Classifier",
    "GATv2EdgeLayer",
    "EGraphSAGE",
    "EGraphSAGEPaper",
    "EGraphSAGELayer",
    "EGraphSAGELayerPaper",
    "EGraphSAGEPlusPlus",
    "EGraphSAGEPlusPlusConv",
    "EGSPPConv",
    "EResGAT",
    "EResGATConv",
    "EResGATLayer",
    "ModifiedEGraphSAGE",
    "build_bipartite_graph",
    "build_line_graph",
    "FeCoGraph",
    "FeCoGraphConfig",
    "AdaptiveAugmenter",
    "ClientData",
    "to_line_graph",
    "TGN_IDS",
    "TemporalEncoding",
    "TGNSpatialConv",
    "ThreeD_IDS",
    "MultiLayerPMDiffusion",
    "PeronaMalikDiffusionConv",
    "SMTStatisticalDisentangler",
    "RepresentationalDisentangler",
    "TwoStageClassifier",
]
