"""
Walk-Forward (Prequential) Evaluation for AnchorIDS & Flow Baselines (Uncapped 10s)
===================================================================================
Reconstructs chronological 1-hour blocks (Train 29m | Purge 1m | Val 14m | Purge 1m | Test 15m)
from `datasets/<Dataset>_uncapped_10s/graphs/{train,val,test}_graphs.pkl` and evaluates
all 8 flow-level models block-by-block with zero future leakage:
  - Models: AnchorIDS, Edge-MLP, Edge-GATv2, E-GraphSAGE, E-GraphSAGE++,
            3D-IDS, E-ResGAT, FeCoGraph
  - Variant A (--mode expanding): Fresh model per block b, trained on Blocks 1..b-1 + B_b(Train)
  - Variant B (--mode continual): Single model walking forward, fine-tuned on B_b(Train) + replay buffer
"""

import os
import sys
import json
import time
import pickle
import argparse
import statistics as st
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from models import (
    AnchorIDS,
    precompute_edge_descriptors,
    ContinuousPowerLawFocalLoss,
    create_baseline_model,
)
from models.baselines import threed_ids

DATASET_DIRS = {
    "Edge-IIoTset": "EdgeIIoTset_uncapped_10s",
    "NF-UNSW-NB15": "NFUNSW_NB15_uncapped_10s",
    "NF-BoT-IoT": "NFBoTIoT_uncapped_10s",
    "NF-CSE-CIC-IDS2018": "NFCSE_CICIDS2018_uncapped_10s",
    "NF-ToN-IoT": "NFToNIoT_uncapped_10s",
}

ALL_MODELS = [
    "AnchorIDS",
    "Edge-MLP",
    "Edge-GATv2",
    "E-GraphSAGE",
    "E-GraphSAGE++",
    "3D-IDS",
    "E-ResGAT",
    "FeCoGraph",
]

LINE_GRAPH_MODELS = {"E-ResGAT", "FeCoGraph"}


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def fast_line_graph(ei: torch.Tensor, max_inc: int = 64, max_edges: int = 250_000) -> torch.Tensor:
    """Fully vectorized deterministic CPU line-graph builder (zero Python node loop, zero CUDA launch overhead)."""
    E = ei.size(1)
    orig_dev = ei.device
    if E <= 1:
        return torch.empty(2, 0, dtype=torch.long, device=orig_dev)

    ei_cpu = ei.detach().cpu()
    endpoint = torch.cat([ei_cpu[0], ei_cpu[1]], dim=0)
    eid = torch.cat([torch.arange(E, dtype=torch.long), torch.arange(E, dtype=torch.long)], dim=0)
    order = torch.argsort(endpoint, stable=True)
    endpoint, eid = endpoint[order], eid[order]

    _, counts = torch.unique_consecutive(endpoint, return_counts=True)
    g_mask = counts >= 2
    if not g_mask.any():
        return torch.empty(2, 0, dtype=torch.long, device=orig_dev)

    starts = torch.zeros_like(counts)
    if counts.numel() > 1:
        starts[1:] = torch.cumsum(counts[:-1], dim=0)

    g_starts = starts[g_mask]
    g_k = counts[g_mask]
    g_step = torch.clamp(g_k // max_inc, min=1)
    g_kept = torch.clamp((g_k + g_step - 1) // g_step, max=max_inc)

    kept_starts = torch.zeros_like(g_kept)
    if g_kept.numel() > 1:
        kept_starts[1:] = torch.cumsum(g_kept[:-1], dim=0)
    tot_kept = int(g_kept.sum().item())

    grp_id = torch.repeat_interleave(torch.arange(g_kept.numel(), dtype=torch.long), g_kept)
    local_idx = torch.arange(tot_kept, dtype=torch.long) - kept_starts[grp_id]
    kept_eid = eid[g_starts[grp_id] + local_idx * g_step[grp_id]]

    pair_counts = g_kept * g_kept
    pair_starts = torch.zeros_like(pair_counts)
    if pair_counts.numel() > 1:
        pair_starts[1:] = torch.cumsum(pair_counts[:-1], dim=0)
    tot_pairs = int(pair_counts.sum().item())

    pair_grp = torch.repeat_interleave(torch.arange(g_kept.numel(), dtype=torch.long), pair_counts)
    pair_local = torch.arange(tot_pairs, dtype=torch.long) - pair_starts[pair_grp]
    k_per_pair = g_kept[pair_grp]
    base = kept_starts[pair_grp]
    src = kept_eid[base + (pair_local // k_per_pair)]
    dst = kept_eid[base + (pair_local % k_per_pair)]

    mask = src != dst
    if not mask.any():
        return torch.empty(2, 0, dtype=torch.long, device=orig_dev)

    lg_ei = torch.stack([src[mask], dst[mask]], dim=0)
    if lg_ei.size(1) > max_edges:
        gen = torch.Generator(device="cpu").manual_seed(42)
        perm = torch.randperm(lg_ei.size(1), generator=gen, device="cpu")[:max_edges]
        lg_ei = lg_ei[:, perm]
    return lg_ei.to(orig_dev)


class FlowModelAdapter(nn.Module):
    """Unified forward/loss adapter for AnchorIDS and all 7 flow-level paper baselines."""

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        benign_idx: int = 0,
        node_dim: int = 8,
        edge_dim: int = 15,
    ):
        super().__init__()
        if model_name not in ALL_MODELS:
            raise ValueError(f"Unsupported model '{model_name}'. Expected one of {ALL_MODELS}")
        self.model_name = model_name
        self.num_classes = num_classes
        self.benign_idx = benign_idx
        self.is_line_graph = model_name in LINE_GRAPH_MODELS
        self.last_aux_loss: Optional[torch.Tensor] = None
        self.last_h_next: Optional[torch.Tensor] = None

        if model_name == "AnchorIDS":
            self.core = AnchorIDS(
                in_dim=node_dim,
                edge_dim=edge_dim,
                num_classes=num_classes,
                benign_idx=benign_idx,
            )
        else:
            self.core = create_baseline_model(
                model_name=model_name,
                num_classes=num_classes,
                in_node_dim=node_dim,
                in_edge_dim=edge_dim,
                bidir=(True if model_name == "E-GraphSAGE" else None),
            )

    def forward_line_graph(self, lg_ei: torch.Tensor, ea: torch.Tensor) -> torch.Tensor:
        """Forward pass on a pre-built line-graph chunk (E-ResGAT / FeCoGraph)."""
        self.last_aux_loss = None
        self.last_h_next = None
        if ea.size(0) == 0:
            return ea.new_zeros(0, self.num_classes)
        if self.model_name == "E-ResGAT":
            return self.core(lg_ei, ea)
        if self.model_name == "FeCoGraph":
            h = self.core.encode(ea.float(), lg_ei)
            return self.core.classifier(h)
        raise RuntimeError(f"forward_line_graph called for non-line-graph model {self.model_name}")

    def _prepare_threed_item(self, x: torch.Tensor, ei: torch.Tensor, ea: torch.Tensor, target_device: torch.device):
        ei_cpu = ei.detach().cpu()
        ea_cpu = ea.detach().cpu()
        n_glob = max(int(ei_cpu.max().item()) + 1 if ei_cpu.numel() else 1, x.size(0))
        uniq = torch.unique(ei_cpu.flatten())
        g2l = torch.full((n_glob,), -1, dtype=torch.long)
        g2l[uniq] = torch.arange(uniq.numel())
        edge_local = g2l[ei_cpu]
        n_local = int(uniq.numel())

        h_np = self.core.stat.batch(ea_cpu.numpy())
        self.core.stat._cache.clear()
        h_stat = torch.as_tensor(h_np, dtype=torch.float32, device=target_device)
        edge_local_d = edge_local.to(target_device)
        M = threed_ids.build_sparse_M(edge_local, n_local, None).to(target_device)
        MT = M.t().coalesce()
        t_vec = ea_cpu[:, 4].clamp(min=0.0).to(target_device)
        t_zeros = torch.zeros_like(t_vec)
        l_i = torch.zeros(edge_local_d.size(1), dtype=torch.long, device=target_device)
        l_j = torch.ones(edge_local_d.size(1), dtype=torch.long, device=target_device)
        h_dim = self.core.hidden
        x_prev = torch.zeros(n_local, h_dim, device=target_device)
        m_prev = torch.zeros(n_local, h_dim, device=target_device)
        return h_stat, edge_local_d, n_local, M, MT, t_vec, t_zeros, l_i, l_j, x_prev, m_prev

    def forward(
        self,
        x: torch.Tensor,
        ei: torch.Tensor,
        ea: torch.Tensor,
        edge_batch: Optional[torch.Tensor] = None,
        static_desc: Optional[torch.Tensor] = None,
        proto_idx: Optional[torch.Tensor] = None,
        h_prev: Optional[torch.Tensor] = None,
        block_cache: Optional[dict] = None,
        cache_key: Optional[tuple] = None,
        cache_store: bool = True,
    ) -> torch.Tensor:
        self.last_aux_loss = None
        self.last_h_next = None

        if ea.size(0) == 0:
            return ea.new_zeros(0, self.num_classes)

        if self.model_name == "AnchorIDS":
            out = self.core.forward_flow(
                x, ei, ea,
                edge_batch=edge_batch,
                static_desc=static_desc,
                proto_idx=proto_idx,
                h_prev=h_prev,
            )
            logits = out[0]
            tail = out[-1]
            self.last_h_next = tail if (isinstance(tail, torch.Tensor) and tail.ndim == 2 and tail.size(-1) == 6) else None
            self.last_aux_loss = self.core.ortho_w * self.core.last_ortho_reg
            return logits

        if self.model_name == "Edge-MLP":
            return self.core(x=x, edge_index=ei, edge_attr=ea)

        if self.model_name == "Edge-GATv2":
            return self.core(x, ei, ea)

        if self.model_name == "E-GraphSAGE":
            return self.core(None, ei, ea)

        if self.model_name == "E-GraphSAGE++":
            h, e = self.core.encode(x, ei, ea)
            E = ea.size(0)
            tkey = ("egspp_tgt", E)
            if block_cache is not None and tkey in block_cache:
                tgt_e = block_cache[tkey]
            else:
                tgt_e = torch.arange(E, device=ea.device)
                if block_cache is not None and cache_store:
                    block_cache[tkey] = tgt_e
            return self.core.classify(h, e, ei[0], ei[1], tgt_e)

        if self.model_name == "3D-IDS":
            dev = ea.device
            if block_cache is not None and cache_key is not None and cache_key in block_cache:
                item = block_cache[cache_key]
            else:
                item = self._prepare_threed_item(x, ei, ea, dev)
                if block_cache is not None and cache_key is not None and cache_store:
                    block_cache[cache_key] = item

            h_stat, edge_local, n_local, M, MT, t_vec, t_zeros, l_i, l_j, x_prev, m_prev = item

            h = self.core.edge_proj(h_stat)
            x_local, _, l_dis = self.core.rep(h, edge_local, t_vec, t_vec, l_i, l_j, x_prev, m_prev, n_local)
            S = self.core.diff.layer_temporal_coeff(l_i, l_j, t_vec, t_zeros)
            X_local = self.core.diff(x_local, M, MT, S)
            u, v = edge_local
            z = torch.cat([X_local[u], X_local[v], h], dim=-1)
            _, multi_logits = self.core.clf(z)
            self.last_aux_loss = 0.05 * l_dis
            return multi_logits

        if self.is_line_graph:
            lg_ei = fast_line_graph(ei.detach().cpu()).to(ea.device)
            return self.forward_line_graph(lg_ei, ea)

        raise RuntimeError(f"Unhandled model {self.model_name}")


def load_blocks(dataset_name: str, data_dir: Optional[str] = None):
    gdir = data_dir if data_dir else os.path.join(ROOT_DIR, "datasets", DATASET_DIRS[dataset_name], "graphs")
    with open(os.path.join(gdir, "class_names.json"), "r", encoding="utf-8") as f:
        cinfo = json.load(f)
    if isinstance(cinfo, dict) and "class_names" in cinfo:
        class_names = cinfo["class_names"]
    elif isinstance(cinfo, list):
        class_names = cinfo
    else:
        class_names = [cinfo[str(i)] for i in range(len(cinfo))]
    cname_to_id = {c: i for i, c in enumerate(class_names)}
    benign_idx = cname_to_id.get("Benign", 0)

    blocks = defaultdict(lambda: {"train": [], "val": [], "test": []})
    for split in ("train", "val", "test"):
        with open(os.path.join(gdir, f"{split}_graphs.pkl"), "rb") as f:
            graphs = pickle.load(f)
        for g in graphs:
            bid = int(float(g.window_start_unix) // 3600.0)
            y = torch.tensor([cname_to_id[str(lbl)] for lbl in g.edge_attack_names], dtype=torch.long)
            g.y = y
            blocks[bid][split].append(g)

    ordered = []
    for bid in sorted(blocks.keys()):
        b = blocks[bid]
        if len(b["train"]) > 0 and len(b["val"]) > 0 and len(b["test"]) > 0:
            ordered.append((bid, b["train"], b["val"], b["test"]))
    return ordered, class_names, benign_idx


def compute_zscore_stats(graphs: List[Data]):
    xs = torch.cat([g.x.float() for g in graphs], dim=0)
    es = torch.cat([g.edge_attr.float() for g in graphs], dim=0)
    x_mean = xs.mean(dim=0)
    x_std = xs.std(dim=0).clamp(min=1e-5)
    e_mean = es.mean(dim=0)
    e_std = es.std(dim=0).clamp(min=1e-5)
    return x_mean, x_std, e_mean, e_std


def prepare_tensors(
    graphs: List[Data],
    x_mean: torch.Tensor,
    x_std: torch.Tensor,
    e_mean: torch.Tensor,
    e_std: torch.Tensor,
    need_descriptors: bool = True,
    device: Optional[torch.device] = None,
):
    prepared = []
    for g in graphs:
        x_norm = (g.x.float() - x_mean) / x_std
        raw_e = g.edge_attr.float()
        if need_descriptors:
            sd, pidx, _ = precompute_edge_descriptors(raw_e)
            eb = torch.zeros(g.edge_index.size(1), dtype=torch.long)
        else:
            sd = None
            pidx = None
            eb = None
        e_norm = (raw_e - e_mean) / e_std
        ei = g.edge_index
        y = g.y
        if device is not None:
            x_norm = x_norm.to(device)
            ei = ei.to(device)
            e_norm = e_norm.to(device)
            y = y.to(device)
            if sd is not None:
                sd = sd.to(device)
            if pidx is not None:
                pidx = pidx.to(device)
            if eb is not None:
                eb = eb.to(device)
        prepared.append((x_norm, ei, e_norm, sd, pidx, y, eb))
    return prepared


def _get_lg_chunk(
    ei: torch.Tensor,
    s: int,
    e: int,
    block_cache: Optional[dict],
    split_key: str,
    g_idx: int,
    cache_store: bool,
    device: torch.device,
) -> torch.Tensor:
    ckey = ("lg", split_key, g_idx, s)
    if block_cache is not None and ckey in block_cache:
        return block_cache[ckey]
    lg_ei = fast_line_graph(ei[:, s:e]).to(device)
    if block_cache is not None and cache_store:
        block_cache[ckey] = lg_ei
    return lg_ei


def run_epoch_train(
    model: FlowModelAdapter,
    items,
    optimizer,
    criterion,
    device: torch.device,
    lg_chunk_size: int = 1000,
    block_cache: Optional[dict] = None,
    split_key: str = "train",
    n_replay: int = 0,
):
    model.train()
    h_prev = None
    total_loss = torch.zeros((), dtype=torch.float64, device=device)
    n_edges = 0

    for g_idx, (x, ei, ea, sd, pidx, y, eb) in enumerate(items):
        if g_idx <= n_replay:
            h_prev = None
        E = ei.size(1)
        if E == 0:
            continue

        if model.is_line_graph:
            optimizer.zero_grad(set_to_none=True)
            for s in range(0, E, lg_chunk_size):
                e = min(s + lg_chunk_size, E)
                lg_ei = _get_lg_chunk(ei, s, e, block_cache, split_key, g_idx, cache_store=True, device=device)
                ea_c = ea[s:e] if ea.device == device else ea[s:e].to(device)
                y_c = y[s:e] if y.device == device else y[s:e].to(device)
                logits_c = model.forward_line_graph(lg_ei, ea_c)
                weight = float(e - s) / float(E)
                loss_c = criterion(logits_c.float(), y_c) * weight
                loss_c.backward()
                total_loss = total_loss + loss_c.detach().to(torch.float64) * float(E)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            n_edges += E
        else:
            x_d = x if x.device == device else x.to(device)
            ei_d = ei if ei.device == device else ei.to(device)
            ea_d = ea if ea.device == device else ea.to(device)
            y_d = y if y.device == device else y.to(device)
            sd_d = None if sd is None else (sd if sd.device == device else sd.to(device))
            pidx_d = None if pidx is None else (pidx if pidx.device == device else pidx.to(device))
            eb_d = None if eb is None else (eb if eb.device == device else eb.to(device))

            optimizer.zero_grad(set_to_none=True)
            logits = model(
                x_d, ei_d, ea_d,
                edge_batch=eb_d,
                static_desc=sd_d,
                proto_idx=pidx_d,
                h_prev=h_prev,
                block_cache=block_cache,
                cache_key=("3d", split_key, g_idx),
                cache_store=True,
            )
            loss = criterion(logits.float(), y_d)
            if model.last_aux_loss is not None:
                loss = loss + model.last_aux_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            h_prev = model.last_h_next.detach() if model.last_h_next is not None else None
            total_loss = total_loss + loss.detach().to(torch.float64) * float(E)
            n_edges += E

    return float(total_loss.item()) / max(1, n_edges)


@torch.no_grad()
def eval_val_f1_only(
    model: FlowModelAdapter,
    items,
    num_classes: int,
    device: torch.device,
    lg_chunk_size: int = 1000,
    block_cache: Optional[dict] = None,
    split_key: str = "val",
) -> float:
    """Fast GPU bincount Macro-F1 matching sklearn f1_score(..., average='macro', zero_division=0)."""
    model.eval()
    h_prev = None
    conf = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)

    for g_idx, (x, ei, ea, sd, pidx, y, eb) in enumerate(items):
        E = ei.size(1)
        if E == 0:
            continue

        if model.is_line_graph:
            for s in range(0, E, lg_chunk_size):
                e = min(s + lg_chunk_size, E)
                lg_ei = _get_lg_chunk(ei, s, e, block_cache, split_key, g_idx, cache_store=True, device=device)
                ea_c = ea[s:e] if ea.device == device else ea[s:e].to(device)
                y_c = y[s:e] if y.device == device else y[s:e].to(device)
                logits_c = model.forward_line_graph(lg_ei, ea_c)
                pred_c = logits_c.argmax(dim=-1)
                conf += torch.bincount(
                    y_c * num_classes + pred_c,
                    minlength=num_classes * num_classes,
                ).view(num_classes, num_classes)
        else:
            x_d = x if x.device == device else x.to(device)
            ei_d = ei if ei.device == device else ei.to(device)
            ea_d = ea if ea.device == device else ea.to(device)
            y_d = y if y.device == device else y.to(device)
            sd_d = None if sd is None else (sd if sd.device == device else sd.to(device))
            pidx_d = None if pidx is None else (pidx if pidx.device == device else pidx.to(device))
            eb_d = None if eb is None else (eb if eb.device == device else eb.to(device))

            logits = model(
                x_d, ei_d, ea_d,
                edge_batch=eb_d,
                static_desc=sd_d,
                proto_idx=pidx_d,
                h_prev=h_prev,
                block_cache=block_cache,
                cache_key=("3d", split_key, g_idx),
                cache_store=True,
            )
            h_prev = model.last_h_next
            pred = logits.argmax(dim=-1)
            conf += torch.bincount(
                y_d * num_classes + pred,
                minlength=num_classes * num_classes,
            ).view(num_classes, num_classes)

    diag = conf.diag()
    tp = diag.to(torch.float64)
    denom = (2 * diag + (conf.sum(0) - diag) + (conf.sum(1) - diag)).to(torch.float64)
    present = denom > 0
    if not present.any():
        return 0.0
    return float((2.0 * tp[present] / denom[present]).mean().item() * 100.0)


@torch.no_grad()
def evaluate_items(
    model: FlowModelAdapter,
    items,
    num_classes: int,
    benign_idx: int,
    device: torch.device,
    lg_chunk_size: int = 1000,
    block_cache: Optional[dict] = None,
    split_key: str = "val",
):
    model.eval()
    h_prev = None
    all_preds, all_y, all_atk_probs = [], [], []
    cache_store = (split_key != "test")

    for g_idx, (x, ei, ea, sd, pidx, y, eb) in enumerate(items):
        E = ei.size(1)
        if E == 0:
            continue

        if model.is_line_graph:
            for s in range(0, E, lg_chunk_size):
                e = min(s + lg_chunk_size, E)
                lg_ei = _get_lg_chunk(ei, s, e, block_cache, split_key, g_idx, cache_store=cache_store, device=device)
                ea_c = ea[s:e] if ea.device == device else ea[s:e].to(device)
                logits_c = model.forward_line_graph(lg_ei, ea_c)
                probs = F.softmax(logits_c.float(), dim=-1)
                atk_prob = 1.0 - probs[:, benign_idx]
                all_preds.append(logits_c.argmax(dim=-1).cpu().numpy())
                all_y.append(y[s:e].detach().cpu().numpy())
                all_atk_probs.append(atk_prob.cpu().numpy())
        else:
            x_d = x if x.device == device else x.to(device)
            ei_d = ei if ei.device == device else ei.to(device)
            ea_d = ea if ea.device == device else ea.to(device)
            sd_d = None if sd is None else (sd if sd.device == device else sd.to(device))
            pidx_d = None if pidx is None else (pidx if pidx.device == device else pidx.to(device))
            eb_d = None if eb is None else (eb if eb.device == device else eb.to(device))

            logits = model(
                x_d, ei_d, ea_d,
                edge_batch=eb_d,
                static_desc=sd_d,
                proto_idx=pidx_d,
                h_prev=h_prev,
                block_cache=block_cache,
                cache_key=("3d", split_key, g_idx),
                cache_store=cache_store,
            )
            h_prev = model.last_h_next
            probs = F.softmax(logits.float(), dim=-1)
            atk_prob = 1.0 - probs[:, benign_idx]
            all_preds.append(logits.argmax(dim=-1).cpu().numpy())
            all_y.append(y.detach().cpu().numpy())
            all_atk_probs.append(atk_prob.cpu().numpy())

    y_true = np.concatenate(all_y) if all_y else np.empty((0,), dtype=np.int64)
    y_pred = np.concatenate(all_preds) if all_preds else np.empty((0,), dtype=np.int64)
    atk_prob = np.concatenate(all_atk_probs) if all_atk_probs else np.empty((0,), dtype=np.float32)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0) if y_true.size else 0.0
    acc = float(accuracy_score(y_true, y_pred) * 100.0) if y_true.size else 0.0
    is_ben = (y_true == benign_idx)
    pred_atk = (y_pred != benign_idx)
    fp = int((pred_atk & is_ben).sum())
    tn = int((~pred_atk & is_ben).sum())
    far = float(fp / max(1, fp + tn) * 100.0)

    y_bin = (~is_ben).astype(np.int64)
    if len(np.unique(y_bin)) > 1:
        roc_auc = float(roc_auc_score(y_bin, atk_prob) * 100.0)
        pr_auc = float(average_precision_score(y_bin, atk_prob) * 100.0)
    else:
        roc_auc, pr_auc = float("nan"), float("nan")

    return {
        "macro_f1": macro_f1, "acc": acc, "far": far,
        "roc_auc": roc_auc, "pr_auc": pr_auc,
        "y_true": y_true, "y_pred": y_pred, "atk_prob": atk_prob,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Edge-IIoTset", choices=list(DATASET_DIRS.keys()))
    ap.add_argument("--model", default="AnchorIDS", choices=ALL_MODELS)
    ap.add_argument("--mode", default="continual", choices=["expanding", "continual"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--replay_per_class", type=int, default=8)
    ap.add_argument("--max_blocks", type=int, default=0, help="0 = all blocks")
    ap.add_argument(
        "--lg_chunk_size",
        type=int,
        default=1000,
        help="Mini-batch flow chunk size for deterministic fast_line_graph (E-ResGAT, FeCoGraph)",
    )
    ap.add_argument("--data_dir", default=None, help="Optional path to <Dataset>_uncapped_10s/graphs directory")
    ap.add_argument("--out_dir", default=None, help="Optional output directory (defaults to results/)")
    args = ap.parse_args()
    if args.lg_chunk_size < 1:
        raise ValueError(f"--lg_chunk_size must be >= 1, got {args.lg_chunk_size}")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blocks, class_names, benign_idx = load_blocks(args.dataset, data_dir=args.data_dir)
    if args.max_blocks > 0:
        blocks = blocks[:args.max_blocks]
    if not blocks:
        raise RuntimeError(f"No valid 1-hour blocks found for dataset {args.dataset}")
    num_classes = len(class_names)
    node_dim = int(blocks[0][1][0].x.size(1))
    edge_dim = int(blocks[0][1][0].edge_attr.size(1))

    out_dir = args.out_dir if args.out_dir else os.path.join(ROOT_DIR, "results")
    out_path = os.path.join(
        out_dir,
        f"walk_forward_{args.dataset}_{args.model}_{args.mode}.json",
    )

    past_all_graphs: List[Data] = []
    replay_by_cls: Dict[int, List[Data]] = defaultdict(list)

    continual_model = None
    if args.mode == "continual":
        continual_model = FlowModelAdapter(
            model_name=args.model,
            num_classes=num_classes,
            benign_idx=benign_idx,
            node_dim=node_dim,
            edge_dim=edge_dim,
        ).to(device)
        total_params = sum(p.numel() for p in continual_model.parameters() if p.requires_grad)
    else:
        tmp_model = FlowModelAdapter(
            model_name=args.model,
            num_classes=num_classes,
            benign_idx=benign_idx,
            node_dim=node_dim,
            edge_dim=edge_dim,
        )
        total_params = sum(p.numel() for p in tmp_model.parameters() if p.requires_grad)
        del tmp_model

    print(
        f"Walk-Forward ({args.mode}) | model={args.model} | params={total_params:,} | "
        f"{args.dataset} | C={num_classes} | blocks={len(blocks)} | device={device}"
        + (f" | lg_chunk_size={args.lg_chunk_size}" if args.model in LINE_GRAPH_MODELS else "")
    )

    block_results = []
    pooled_true, pooled_pred, pooled_prob = [], [], []
    need_descriptors = (args.model == "AnchorIDS")
    chrono_counter = 0
    t0 = time.time()

    for idx, (bid, b_tr, b_va, b_te) in enumerate(blocks):
        if args.mode == "expanding":
            n_replay = 0
            train_graphs = past_all_graphs + b_tr
            model = FlowModelAdapter(
                model_name=args.model,
                num_classes=num_classes,
                benign_idx=benign_idx,
                node_dim=node_dim,
                edge_dim=edge_dim,
            ).to(device)
        else:
            seen_ids = set()
            replay_pairs = []
            # Select up to replay_per_class unique graphs per class (rarest classes first)
            for _, glist in sorted(replay_by_cls.items(), key=lambda kv: len(kv[1])):
                picked = 0
                for cid, g in reversed(glist):
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        replay_pairs.append((cid, g))
                        picked += 1
                        if picked >= args.replay_per_class:
                            break
            replay_pairs.sort(key=lambda pair: pair[0])
            replay_graphs = [g for _, g in replay_pairs]
            n_replay = len(replay_graphs)
            train_graphs = replay_graphs + b_tr
            model = continual_model

        norm_src = past_all_graphs + b_tr
        x_mean, x_std, e_mean, e_std = compute_zscore_stats(norm_src)

        cls_counts = torch.bincount(
            torch.cat([g.y for g in train_graphs], dim=0), minlength=num_classes
        ).clamp(min=1).float()
        criterion = ContinuousPowerLawFocalLoss(class_counts=cls_counts, gamma=1.5, alpha=0.35).to(device)

        tr_items = prepare_tensors(train_graphs, x_mean, x_std, e_mean, e_std, need_descriptors=need_descriptors, device=device)
        va_items = prepare_tensors(b_va, x_mean, x_std, e_mean, e_std, need_descriptors=need_descriptors, device=device)
        te_items = prepare_tensors(b_te, x_mean, x_std, e_mean, e_std, need_descriptors=need_descriptors, device=None)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

        best_val_f1 = -1.0
        best_state = None
        no_imp = 0
        block_cache: dict = {}

        for ep in range(1, args.epochs + 1):
            run_epoch_train(
                model, tr_items, optimizer, criterion, device,
                lg_chunk_size=args.lg_chunk_size, block_cache=block_cache, split_key="train",
                n_replay=n_replay,
            )
            scheduler.step()
            val_f1 = eval_val_f1_only(
                model, va_items, num_classes, device,
                lg_chunk_size=args.lg_chunk_size, block_cache=block_cache, split_key="val",
            )
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= args.patience and ep >= 5:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)

        n_tr_items, n_va_items, n_te_items = len(tr_items), len(va_items), len(te_items)
        te_res = evaluate_items(
            model, te_items, num_classes, benign_idx, device,
            lg_chunk_size=args.lg_chunk_size, block_cache=block_cache, split_key="test",
        )
        del tr_items, va_items, te_items, best_state
        block_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        pooled_true.append(te_res.pop("y_true"))
        pooled_pred.append(te_res.pop("y_pred"))
        pooled_prob.append(te_res.pop("atk_prob"))

        rec = {
            "block_id": bid,
            "n_train": n_tr_items,
            "n_val": n_va_items,
            "n_test": n_te_items,
            **te_res,
        }
        block_results.append(rec)
        print(
            f"  Block {idx+1:2d}/{len(blocks)} (hr={bid:2d}) | "
            f"F1={te_res['macro_f1']:6.2f}% | Acc={te_res['acc']:6.2f}% | FAR={te_res['far']:5.2f}%",
            flush=True,
        )

        atomic_save(
            {
                "dataset": args.dataset,
                "model": args.model,
                "mode": args.mode,
                "seed": args.seed,
                "params": total_params,
                "lg_chunk_size": args.lg_chunk_size if args.model in LINE_GRAPH_MODELS else None,
                "completed_blocks": len(block_results),
                "total_blocks": len(blocks),
                "blocks": block_results,
            },
            out_path,
        )

        past_all_graphs.extend(b_tr + b_va + b_te)
        if args.mode == "continual":
            for g in (b_tr + b_va + b_te):
                cid = chrono_counter
                chrono_counter += 1
                for c in torch.unique(g.y).tolist():
                    if c != benign_idx:
                        replay_by_cls[c].append((cid, g))

    y_t = np.concatenate(pooled_true)
    y_p = np.concatenate(pooled_pred)
    y_pr = np.concatenate(pooled_prob)
    is_ben = (y_t == benign_idx)
    pred_atk = (y_p != benign_idx)
    fp = int((pred_atk & is_ben).sum())
    tn = int((~pred_atk & is_ben).sum())
    y_bin = (~is_ben).astype(np.int64)

    pooled_metrics = {
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0) * 100.0),
        "acc": float(accuracy_score(y_t, y_p) * 100.0),
        "far": float(fp / max(1, fp + tn) * 100.0),
        "roc_auc": float(roc_auc_score(y_bin, y_pr) * 100.0) if len(np.unique(y_bin)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y_bin, y_pr) * 100.0) if len(np.unique(y_bin)) > 1 else float("nan"),
        "total_test_flows": int(len(y_t)),
    }

    f1s = [r["macro_f1"] for r in block_results]
    accs = [r["acc"] for r in block_results]
    fars = [r["far"] for r in block_results]
    per_block_summary = {
        "macro_f1_mean": st.mean(f1s),
        "macro_f1_std": st.stdev(f1s) if len(f1s) > 1 else 0.0,
        "acc_mean": st.mean(accs),
        "acc_std": st.stdev(accs) if len(accs) > 1 else 0.0,
        "far_mean": st.mean(fars),
        "far_std": st.stdev(fars) if len(fars) > 1 else 0.0,
    }

    out = {
        "dataset": args.dataset,
        "model": args.model,
        "mode": args.mode,
        "seed": args.seed,
        "params": total_params,
        "lg_chunk_size": args.lg_chunk_size if args.model in LINE_GRAPH_MODELS else None,
        "num_blocks": len(block_results),
        "elapsed_sec": round(time.time() - t0, 2),
        "per_block_summary": per_block_summary,
        "pooled_metrics": pooled_metrics,
        "blocks": block_results,
    }
    atomic_save(out, out_path)

    print(f"\n=== Walk-Forward Summary ({args.dataset}, {args.model}, {args.mode}) ===")
    print(f"Per-Block Mean ± Std : F1={per_block_summary['macro_f1_mean']:.2f}±{per_block_summary['macro_f1_std']:.2f}% | Acc={per_block_summary['acc_mean']:.2f}% | FAR={per_block_summary['far_mean']:.2f}%")
    print(f"Pooled Test ({pooled_metrics['total_test_flows']:,} flows): F1={pooled_metrics['macro_f1']:.2f}% | Acc={pooled_metrics['acc']:.2f}% | FAR={pooled_metrics['far']:.2f}% | ROC-AUC={pooled_metrics['roc_auc']:.2f}%")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
