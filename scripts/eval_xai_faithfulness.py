"""
eval_xai_faithfulness.py
========================
Quantitative XAI faithfulness & prototype-separability evaluation for AnchorIDS:
  1. Feature Attribution Faithfulness (Top-3 Grad-attributed edge features vs. 3 Random features):
     Measures mean target-class probability drop (Comprehensiveness) and prediction flip rate.
  2. Prototype Geometry Margin (HingeMultiProtoBenignHead):
     Measures cosine margin between Benign sub-prototypes (K_b=3) and attack prototypes.
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.anchorids import AnchorIDS
from engine.data_loader import load_and_pack_dataset, build_edge_capped_slices, DATASET_CONFIGS, DEVICE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Edge-IIoTset", choices=list(DATASET_CONFIGS.keys()))
    ap.add_argument("--ckpt", default=None, help="Path to saved AnchorIDS .pt checkpoint")
    ap.add_argument("--top-k", type=int, default=3)
    args = ap.parse_args()

    ds_cfg = DATASET_CONFIGS[args.dataset]
    stores, num_classes, class_names, benign_idx, _ = load_and_pack_dataset(args.dataset, ds_cfg)
    max_edges = ds_cfg.get("max_edges", 28000)
    max_graphs = ds_cfg.get("max_graphs", 512)
    te_store = stores["test"]
    te_slices = build_edge_capped_slices(te_store.edge_ptr, max_graphs=max_graphs, max_edges=max_edges)

    ckpt_path = args.ckpt or os.path.join(
        ROOT, "checkpoints", "3seed", f"anchorids_{args.dataset.lower().replace('-', '_')}_seed42.pt"
    )
    model = AnchorIDS(num_classes=num_classes, benign_idx=benign_idx, bidir_gat=(max_edges <= 32000)).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    for k in list(sd.keys()):
        if k.startswith("temporal_adapter.gru.") and not k.endswith("_l0"):
            sd[k + "_l0"] = sd.pop(k)
    model.load_state_dict(sd)
    model.eval()

    torch.manual_seed(42)
    top_drops, rnd_drops = [], []
    top_flips, rnd_flips = [], []
    ben_margins, atk_margins = [], []

    h_prev = None
    for g0, g1 in te_slices:
        bv, y, eb, ne, _ = te_store.slice_batch(g0, g1)
        if ne == 0:
            continue
        num_g = g1 - g0
        ea = bv.edge_attr.detach().clone().float().requires_grad_(True)

        with torch.backends.cudnn.flags(enabled=False):
            logits, z_final, _, _, h_next = model.forward_flow(
                bv.x.float(), bv.edge_index, ea,
                batch_nodes=bv.batch, edge_batch=eb, h_prev=h_prev,
                static_desc=bv.static_desc.float(), proto_idx=bv.proto_idx, num_g=num_g,
            )
            h_next_det = h_next.detach() if h_next is not None else None
            probs = F.softmax(logits, dim=-1)
            pred = logits.argmax(dim=-1)
            pred_prob = probs.gather(1, pred.unsqueeze(1)).squeeze(1)

            # Gradient attribution wrt edge_attr for predicted class
            model.zero_grad(set_to_none=True)
            logits.gather(1, pred.unsqueeze(1)).sum().backward()
        attr_imp = ea.grad.detach().abs()

        with torch.no_grad():
            # Top-k masked edge_attr
            topk_idx = attr_imp.topk(args.top_k, dim=-1).indices
            ea_top = ea.detach().clone()
            ea_top.scatter_(1, topk_idx, 0.0)
            lg_top, _, _, _, _ = model.forward_flow(
                bv.x.float(), bv.edge_index, ea_top,
                batch_nodes=bv.batch, edge_batch=eb, h_prev=h_prev,
                static_desc=bv.static_desc.float(), proto_idx=bv.proto_idx, num_g=num_g,
            )
            p_top = F.softmax(lg_top, dim=-1).gather(1, pred.unsqueeze(1)).squeeze(1)
            top_drops.append((pred_prob - p_top).cpu())
            top_flips.append((lg_top.argmax(dim=-1) != pred).float().cpu())

            # Random-k masked edge_attr
            rnd_idx = torch.stack([torch.randperm(ea.size(1), device=DEVICE)[:args.top_k] for _ in range(ea.size(0))])
            ea_rnd = ea.detach().clone()
            ea_rnd.scatter_(1, rnd_idx, 0.0)
            lg_rnd, _, _, _, _ = model.forward_flow(
                bv.x.float(), bv.edge_index, ea_rnd,
                batch_nodes=bv.batch, edge_batch=eb, h_prev=h_prev,
                static_desc=bv.static_desc.float(), proto_idx=bv.proto_idx, num_g=num_g,
            )
            p_rnd = F.softmax(lg_rnd, dim=-1).gather(1, pred.unsqueeze(1)).squeeze(1)
            rnd_drops.append((pred_prob - p_rnd).cpu())
            rnd_flips.append((lg_rnd.argmax(dim=-1) != pred).float().cpu())

            # Prototype cosine margins
            zn = F.normalize(z_final.float(), dim=-1)
            pn = F.normalize(model.classifier.prototypes.float(), dim=-1)
            cos_all = zn @ pn.t()
            ben_cols = torch.cat([cos_all[:, benign_idx:benign_idx + 1], cos_all[:, num_classes:]], dim=-1)
            atk_mask = torch.ones(num_classes, dtype=torch.bool, device=DEVICE)
            atk_mask[benign_idx] = False
            atk_cols = cos_all[:, :num_classes][:, atk_mask]
            max_ben = ben_cols.max(dim=-1).values
            max_atk = atk_cols.max(dim=-1).values

            is_ben = (y == benign_idx)
            if is_ben.any():
                ben_margins.append((max_ben[is_ben] - max_atk[is_ben]).cpu())
            if (~is_ben).any():
                atk_margins.append((max_atk[~is_ben] - max_ben[~is_ben]).cpu())

        h_prev = h_next_det

    print(f"\n=== XAI Faithfulness & Prototype Geometry ({args.dataset}, top-k={args.top_k}/15 features) ===")
    print(f"  Top-{args.top_k} Attributed Masking : Mean Prob Drop = {torch.cat(top_drops).mean().item():.4f} | Flip Rate = {torch.cat(top_flips).mean().item()*100:.2f}%")
    print(f"  Random-{args.top_k} Feature Masking : Mean Prob Drop = {torch.cat(rnd_drops).mean().item():.4f} | Flip Rate = {torch.cat(rnd_flips).mean().item()*100:.2f}%")
    print(f"  Benign Prototype Margin (cos_ben - cos_atk on Benign) : {torch.cat(ben_margins).mean().item():+.4f}")
    print(f"  Attack Prototype Margin (cos_atk - cos_ben on Attack) : {torch.cat(atk_margins).mean().item():+.4f}")


if __name__ == "__main__":
    main()
