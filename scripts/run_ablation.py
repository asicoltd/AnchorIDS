"""
run_ablation.py
===============
Component-wise ablation study for AnchorIDS on any benchmark dataset:
  1. Full AnchorIDS (baseline)
  2. w/o DegreeScaledGAT (zeroes spatial node embeddings)
  3. w/o deg_asym (zeroes 3-D directed degree asymmetry)
  4. w/o CompactMFC_FiLM (bypasses transport FiLM conditioning)
  5. w/o Causal GRU (zeros temporal adapter residual)
  6. w/o 3-Proto Benign Head (kb=1 single prototype)
"""

import os
import sys
import argparse
import torch
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.anchorids import AnchorIDS
from models.loss import ContinuousPowerLawFocalLoss
from engine.data_loader import load_and_pack_dataset, build_edge_capped_slices, compute_metrics, DATASET_CONFIGS, DEVICE


class AblatedAnchorIDS(AnchorIDS):
    def __init__(self, ablation: str = "full", **kwargs):
        if ablation == "no_kb3":
            kwargs["kb"] = 1
        super().__init__(**kwargs)
        self.ablation = ablation

    def forward_flow(self, x, edge_index, edge_attr, batch_nodes=None, edge_batch=None,
                     h_prev=None, static_desc=None, proto_idx=None, num_g=None):
        if batch_nodes is None:
            batch_nodes = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if edge_batch is None:
            edge_batch = torch.zeros(edge_attr.size(0), dtype=torch.long, device=x.device)
        if num_g is None:
            num_g = int(edge_batch[-1].item()) + 1 if edge_batch.numel() > 0 else 1

        if self.ablation == "no_gat":
            node_h = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=edge_attr.dtype)
        else:
            if self.bidir_gat and edge_index.numel() > 0 and edge_index.size(1) > 0:
                ei_gat = torch.cat([edge_index, edge_index.flip(0)], dim=1)
                ea_gat = torch.cat([edge_attr, edge_attr], dim=0)
            else:
                ei_gat, ea_gat = edge_index, edge_attr
            _, node_h = self.spatial_encoder(x, ei_gat, edge_attr=ea_gat, batch=batch_nodes)

        src, dst = edge_index[0], edge_index[1]
        if self.ablation != "no_deg_asym" and edge_index.numel() > 0 and edge_index.size(1) > 0:
            ones = torch.ones(edge_index.size(1), device=x.device, dtype=torch.float32)
            deg_out = torch.zeros(x.size(0), device=x.device, dtype=torch.float32).index_add_(0, src, ones)
            deg_in = torch.zeros(x.size(0), device=x.device, dtype=torch.float32).index_add_(0, dst, ones)
            deg_asym = torch.stack([torch.log1p(deg_out[src]), torch.log1p(deg_in[dst]),
                                    torch.log1p(deg_in[dst]) - torch.log1p(deg_out[src])], dim=-1).to(edge_attr.dtype)
        else:
            deg_asym = torch.zeros(edge_attr.size(0), 3, device=x.device, dtype=edge_attr.dtype)

        flow_feat = torch.cat([node_h[src], node_h[dst], edge_attr, deg_asym], dim=-1)
        z_flow = self.flow_pooling.fusion(self.flow_pooling.group_projs[0](flow_feat))

        if self.ablation == "no_film":
            z_mod = z_flow
            gate = torch.full((z_flow.size(0), 1), 0.5, device=x.device, dtype=z_flow.dtype)
        else:
            z_mod, gate = self.mfc_film(z_flow, raw_edge_attr=edge_attr, static_desc=static_desc, proto_idx=proto_idx)

        if self.ablation == "no_gru":
            z_final = z_mod
            alpha = torch.tensor(0.0, device=x.device)
            h_next = None
        else:
            from torch_geometric.utils import scatter, softmax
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="Edge-IIoTset", choices=list(DATASET_CONFIGS.keys()))
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds_cfg = DATASET_CONFIGS[args.dataset]
    stores, num_classes, class_names, benign_idx, counts = load_and_pack_dataset(args.dataset, ds_cfg)
    max_edges, max_graphs = ds_cfg.get("max_edges", 28000), ds_cfg.get("max_graphs", 512)
    tr_sl = build_edge_capped_slices(stores["train"].edge_ptr, max_graphs=max_graphs, max_edges=max_edges)
    va_sl = build_edge_capped_slices(stores["val"].edge_ptr, max_graphs=max_graphs, max_edges=max_edges)
    te_sl = build_edge_capped_slices(stores["test"].edge_ptr, max_graphs=max_graphs, max_edges=max_edges)

    variants = ["full", "no_gat", "no_deg_asym", "no_film", "no_gru", "no_kb3"]
    print(f"\n=== Component-Wise Ablation on {args.dataset} (seed={args.seed}, epochs={args.epochs}) ===")
    for v in variants:
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        model = AblatedAnchorIDS(ablation=v, num_classes=num_classes, benign_idx=benign_idx,
                                 bidir_gat=(max_edges <= 32000)).to(DEVICE)
        crit = ContinuousPowerLawFocalLoss(counts, alpha=0.35, gamma=1.5, min_clip=0.25, max_clip=12.0).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=ds_cfg.get("optimal_lr", 1.5e-3), weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

        best_f1, best_state = -1.0, None
        no_imp = 0
        for ep in range(1, args.epochs + 1):
            model.train(); hp = None
            for g0, g1 in tr_sl:
                bv, y, eb, ne, _ = stores["train"].slice_batch(g0, g1)
                if ne == 0: continue
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _, gt, _, hp = model.forward_flow(bv.x, bv.edge_index, bv.edge_attr, batch_nodes=bv.batch, edge_batch=eb, h_prev=hp, static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1-g0))
                    loss = crit(lg.float(), y) + model.gate_w * (gt.float().mean() - 0.5) ** 2 + model.ortho_w * model.last_ortho_reg
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
                hp = hp.detach() if hp is not None else None
            sched.step()
            if ep % 10 == 0:
                print(f"    [{v}] ep {ep}/{args.epochs}", flush=True)

            model.eval(); hp = None
            conf = torch.zeros((num_classes, num_classes), device=DEVICE, dtype=torch.long)
            with torch.no_grad():
                for g0, g1 in va_sl:
                    bv, y, eb, ne, _ = stores["val"].slice_batch(g0, g1)
                    if ne == 0: continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _, _, _, hp = model.forward_flow(bv.x, bv.edge_index, bv.edge_attr, batch_nodes=bv.batch, edge_batch=eb, h_prev=hp, static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1-g0))
                    idx = y * num_classes + lg.argmax(-1)
                    conf.view(-1).index_add_(0, idx, torch.ones_like(idx, dtype=torch.long))
            tp = conf.diag().float(); pr = tp / (conf.sum(0).float() + 1e-8); rc = tp / (conf.sum(1).float() + 1e-8)
            vf1 = (2 * pr * rc / (pr + rc + 1e-8)).mean().item()
            if vf1 > best_f1:
                best_f1 = vf1; best_state = {k: val.cpu().clone() for k, val in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 10 and ep >= 15:
                    break

        model.load_state_dict({k: val.to(DEVICE) for k, val in best_state.items()}); model.eval(); hp = None
        ts, ps = [], []
        with torch.no_grad():
            for g0, g1 in te_sl:
                bv, y, eb, ne, _ = stores["test"].slice_batch(g0, g1)
                if ne == 0: continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, _, _, _, hp = model.forward_flow(bv.x, bv.edge_index, bv.edge_attr, batch_nodes=bv.batch, edge_batch=eb, h_prev=hp, static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1-g0))
                ts.append(y.cpu().numpy()); ps.append(lg.argmax(-1).cpu().numpy())
        m = compute_metrics(np.concatenate(ts), np.concatenate(ps), num_classes, class_names, benign_idx)
        print(f"  {v:<12} | Acc={m['flow_acc']*100:5.2f}% | Macro-F1={m['macro_f1']*100:5.2f}% | FAR={m['far_fpr']*100:5.2f}%")


if __name__ == "__main__":
    main()
