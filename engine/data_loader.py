"""
Data Loading and High-Speed In-VRAM Batching Engine for AnchorIDS
========================================================================
Handles multi-dataset inductive temporal graph loading, precomputing NetFlow
descriptors, and continuous slice batching directly in GPU VRAM with zero PCIe
re-allocation overhead during training and evaluation.
"""

import os
import sys
import gc
import json
import pickle
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, average_precision_score
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")

DATASET_CONFIGS = {
    'Edge-IIoTset': {
        'dir_name': 'EdgeIIoTset_v13_10m',
        'epochs': 30,
        'max_edges': 24000,
        'max_graphs': 512,
        'alpha': 0.35,
        'max_clip': 12.0,
        'optimal_lr': 1.5e-3,
        'weight_decay': 1e-4,
        'gamma': 1.5,
    },
    'NF-UNSW-NB15': {
        'dir_name': 'NFUNSW_NB15_clean_10s',
        'epochs': 30,
        'max_edges': 28000,
        'max_graphs': 512,
        'alpha': 0.35,
        'max_clip': 12.0,
        'optimal_lr': 1.5e-3,
        'weight_decay': 1e-4,
        'gamma': 1.5,
    },
    'NF-BoT-IoT': {
        'dir_name': 'NFBoTIoT_v13_10m',
        'epochs': 30,
        'max_edges': 28000,
        'max_graphs': 512,
        'alpha': 0.35,
        'max_clip': 12.0,
        'optimal_lr': 1.5e-3,
        'weight_decay': 1e-4,
        'gamma': 1.5,
    },
    'NF-ToN-IoT': {
        'dir_name': 'NFToNIoT_v13_10m',
        'epochs': 30,
        'max_edges': 180000,
        'max_graphs': 512,
        'alpha': 0.35,
        'max_clip': 12.0,
        'optimal_lr': 1.5e-3,
        'weight_decay': 1e-4,
        'gamma': 1.5,
    },
    'NF-CSE-CIC-IDS2018': {
        'dir_name': 'NFCSE_CICIDS2018_v13_10m',
        'epochs': 30,
        'max_edges': 180000,
        'max_graphs': 512,
        'alpha': 0.35,
        'max_clip': 12.0,
        'optimal_lr': 1.5e-3,
        'weight_decay': 1e-4,
        'gamma': 1.5,
    },
}


class BatchView:
    """Lightweight struct for batch slices passed to model forward passes."""
    __slots__ = ('x', 'edge_index', 'edge_attr', 'batch', 'static_desc', 'proto_idx')
    def __init__(self, x, edge_index, edge_attr, batch, static_desc=None, proto_idx=None):
        self.x = x
        self.edge_index = edge_index
        self.edge_attr = edge_attr
        self.batch = batch
        self.static_desc = static_desc
        self.proto_idx = proto_idx


class GpuSplitStore:
    """Stores full train/val/test graph slices pinned in GPU memory."""
    def __init__(self, x, global_edge_index, edge_attr, targets, node_graph_id, edge_graph_id,
                 node_ptr, edge_ptr, static_desc=None, proto_idx=None, device=DEVICE):
        self.device = device
        self.x = x.contiguous().to(device, non_blocking=False)
        self.global_edge_index = global_edge_index.long().contiguous().to(device, non_blocking=False)
        self.edge_attr = edge_attr.contiguous().to(device, non_blocking=False)
        self.targets = targets.long().contiguous().to(device, non_blocking=False)
        self.node_graph_id = node_graph_id.long().contiguous().to(device, non_blocking=False)
        self.edge_graph_id = edge_graph_id.long().contiguous().to(device, non_blocking=False)
        self.node_ptr = node_ptr.long().contiguous()
        self.edge_ptr = edge_ptr.long().contiguous()
        self.static_desc = static_desc.contiguous().to(device, non_blocking=False) if static_desc is not None else None
        self.proto_idx = proto_idx.contiguous().to(device, non_blocking=False) if proto_idx is not None else None
        self.num_graphs = int(len(node_ptr) - 1)
        self.empty_ei = torch.empty((2, 0), dtype=torch.long, device=device)
        self.empty_ea = torch.empty((0, edge_attr.size(1)), dtype=torch.bfloat16 if edge_attr.dtype==torch.bfloat16 else torch.float32, device=device)
        self.empty_t = torch.empty((0,), dtype=torch.long, device=device)
        self.empty_eb = torch.empty((0,), dtype=torch.long, device=device)

    def slice_batch(self, g0, g1):
        n0 = int(self.node_ptr[g0])
        n1 = int(self.node_ptr[g1])
        e0 = int(self.edge_ptr[g0])
        e1 = int(self.edge_ptr[g1])
        bx = self.x[n0:n1]
        bn = self.node_graph_id[n0:n1] - g0
        if e1 > e0:
            bei = self.global_edge_index[:, e0:e1] - n0
            bea = self.edge_attr[e0:e1]
            bt = self.targets[e0:e1]
            eb = self.edge_graph_id[e0:e1] - g0
            s_desc = self.static_desc[e0:e1] if self.static_desc is not None else None
            p_idx = self.proto_idx[e0:e1] if self.proto_idx is not None else None
        else:
            bei = self.empty_ei
            bea = self.empty_ea
            bt = self.empty_t
            eb = self.empty_eb
            s_desc = None
            p_idx = None
        return BatchView(bx, bei, bea, bn, static_desc=s_desc, proto_idx=p_idx), bt, eb, (e1 - e0), e0


def build_edge_capped_slices(edge_ptr, max_graphs=64, max_edges=28000):
    """Partitions continuous time slices such that edge counts stay below GPU VRAM threshold."""
    n = len(edge_ptr) - 1
    slices = []
    g0 = 0
    while g0 < n:
        g1 = g0 + 1
        while g1 < n and (g1 - g0) < max_graphs:
            if int(edge_ptr[g1 + 1] - edge_ptr[g0]) > max_edges:
                break
            g1 += 1
        slices.append((g0, g1))
        g0 = g1
    return slices


def load_and_pack_dataset(ds_name: str, config: dict = None, datasets_dir: str = None, strict_labels: bool = True):
    """
    Loads raw 10-minute inductive temporal graphs and packs them directly into GPU VRAM.
    Precomputes MFC static descriptors and protocol categories once to achieve line-rate speed.
    """
    if config is None:
        config = DATASET_CONFIGS[ds_name]
    if datasets_dir is None:
        datasets_dir = DATASETS_DIR
        
    graphs_dir = os.path.join(datasets_dir, config['dir_name'], 'graphs')
    print(f"\n[{ds_name}] Loading dataset from {graphs_dir}...")
    
    meta_path = os.path.join(graphs_dir, 'class_names.json')
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        class_names = meta['class_names'] if isinstance(meta, dict) and 'class_names' in meta else meta
    else:
        manifest_path = os.path.join(graphs_dir, 'manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)
        class_names = manifest['class_names']
        
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    benign_idx = class_to_idx.get('Benign', class_to_idx.get('benign', 0))
    num_classes = len(class_names)
    print(f"  Classes ({num_classes}): {class_names}")
    print(f"  Benign index: {benign_idx} ({class_names[benign_idx]})")
    
    # Import descriptor function from models
    from models.anchorids import precompute_edge_descriptors
    
    stores = {}
    for sp in ['train', 'val', 'test']:
        pkl_path = os.path.join(graphs_dir, f"{sp}_graphs.pkl")
        print(f"  Loading {sp} graphs from {os.path.basename(pkl_path)}...")
        with open(pkl_path, 'rb') as f:
            graphs = pickle.load(f)
            
        n_off = 0
        e_off = 0
        n_ptr = [0]
        e_ptr = [0]
        
        xs, eis, eas, ts = [], [], [], []
        n_gids, e_gids = [], []
        
        for g_idx, g in enumerate(graphs):
            nnodes = g.x.size(0)
            nedges = g.edge_index.size(1) if (hasattr(g, 'edge_index') and g.edge_index is not None and g.edge_index.numel() > 0) else 0
            
            xs.append(g.x)
            n_gids.append(torch.full((nnodes,), g_idx, dtype=torch.long))
            
            if nedges > 0:
                eis.append(g.edge_index + n_off)
                eas.append(g.edge_attr)
                e_gids.append(torch.full((nedges,), g_idx, dtype=torch.long))
                
                if hasattr(g, 'edge_attack_names') and g.edge_attack_names is not None:
                    names = g.edge_attack_names
                    unknown = sorted({str(n) for n in names if n not in class_to_idx})
                    if unknown:
                        if strict_labels:
                            raise ValueError(f"[{ds_name}/{sp}] Graph {g_idx} contains unknown label(s) not in class_names.json: {unknown}")
                        targets = [class_to_idx.get(name, -1) for name in names]
                    else:
                        targets = [class_to_idx[name] for name in names]
                    ts.append(torch.tensor(targets, dtype=torch.long))
                elif hasattr(g, 'edge_y') and g.edge_y is not None:
                    ey = g.edge_y.view(-1).long()
                    bad_mask = (ey < 0) | (ey >= num_classes)
                    if bad_mask.any():
                        if strict_labels:
                            bad = sorted(set(ey[bad_mask].tolist()))
                            raise ValueError(f"[{ds_name}/{sp}] Graph {g_idx} contains out-of-range edge_y id(s) for C={num_classes}: {bad}")
                        ey = ey.masked_fill(bad_mask, -1)
                    ts.append(ey)
                else:
                    if strict_labels:
                        raise ValueError(f"[{ds_name}/{sp}] Graph {g_idx} has {nedges} edges but is missing both edge_attack_names and edge_y.")
                    ts.append(torch.full((nedges,), -1, dtype=torch.long))
            
            n_off += nnodes
            e_off += nedges
            n_ptr.append(n_off)
            e_ptr.append(e_off)
            
        flat_x = torch.cat(xs, dim=0) if xs else torch.empty((0, 8))
        flat_ei = torch.cat(eis, dim=1) if eis else torch.empty((2, 0), dtype=torch.long)
        flat_ea = torch.cat(eas, dim=0) if eas else torch.empty((0, 15))
        flat_t = torch.cat(ts, dim=0) if ts else torch.empty((0,), dtype=torch.long)
        flat_ngid = torch.cat(n_gids, dim=0) if n_gids else torch.empty((0,), dtype=torch.long)
        flat_egid = torch.cat(e_gids, dim=0) if e_gids else torch.empty((0,), dtype=torch.long)
        
        if flat_ea.numel() > 0:
            static_desc, proto_idx, norm_ea = precompute_edge_descriptors(flat_ea.to(DEVICE))
            norm_ea = norm_ea.to(dtype=torch.bfloat16)
            static_desc = static_desc.to(dtype=torch.bfloat16)
        else:
            static_desc, proto_idx, norm_ea = None, None, flat_ea
        
        stores[sp] = GpuSplitStore(
            flat_x, flat_ei, norm_ea, flat_t, flat_ngid, flat_egid,
            torch.tensor(n_ptr, dtype=torch.long),
            torch.tensor(e_ptr, dtype=torch.long),
            static_desc=static_desc, proto_idx=proto_idx,
            device=DEVICE
        )
        total_mb = (flat_x.element_size()*flat_x.numel() + norm_ea.element_size()*norm_ea.numel() + 
                    (static_desc.element_size()*static_desc.numel() if static_desc is not None else 0)) / 1024**2
        print(f"    -> {sp.upper()}: {len(graphs):,} graphs | {flat_t.size(0):,} flows packed ({total_mb:.1f} MB)")
        del graphs
        gc.collect()
        
    all_y = stores['train'].targets
    counts = [(all_y == c).sum().item() for c in range(num_classes)]
    return stores, num_classes, class_names, benign_idx, counts


def compute_metrics(y_true, y_pred, num_classes: int, class_names: list, benign_idx: int = 0, y_probs: np.ndarray = None):
    """
    Computes all essential NIDS evaluation metrics:
      - Flow Accuracy & Binary Accuracy
      - Macro-F1 & Weighted-F1
      - Binary Precision, Recall / Detection Rate (DR), False Alarm Rate (FAR / FPR)
      - Multi-Class / Binary AUC-ROC & PR-AUC
      - Per-class F1 breakdown
    """
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    y_true_bin = (y_true != benign_idx).astype(int)
    y_pred_bin = (y_pred != benign_idx).astype(int)
    bin_acc = accuracy_score(y_true_bin, y_pred_bin)
    bin_f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    bin_pre = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    bin_rec = recall_score(y_true_bin, y_pred_bin, zero_division=0)
    
    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    # False Alarm Rate (FPR) = FP / (FP + TN)
    far_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    
    # AUC-ROC and PR-AUC
    auc_roc = 0.0
    pr_auc = 0.0
    if y_probs is not None:
        try:
            # Probability of attack = 1.0 - P(Benign)
            prob_attack = 1.0 - y_probs[:, benign_idx]
            if len(np.unique(y_true_bin)) > 1:
                auc_roc = float(roc_auc_score(y_true_bin, prob_attack))
                pr_auc = float(average_precision_score(y_true_bin, prob_attack))
        except Exception:
            pass
            
    present = np.unique(y_true)
    per_c = f1_score(y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0)
    per_c_dict = {class_names[c]: float(per_c[c]) for c in present if c < len(class_names)}
    
    return {
        'flow_acc': float(acc),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'bin_acc': float(bin_acc),
        'bin_f1': float(bin_f1),
        'bin_pre': float(bin_pre),
        'bin_rec': float(bin_rec),
        'far_fpr': far_fpr,
        'auc_roc': auc_roc,
        'pr_auc': pr_auc,
        'tp': int(tp), 'fp': int(fp), 'tn': int(tn), 'fn': int(fn),
        'total_flows': len(y_true),
        'per_class_f1': per_c_dict
    }
