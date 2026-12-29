"""
External 6th Dataset Evaluation: GothamDataset2025
===================================================
Evaluates AnchorIDS, Edge-MLP, and E-GraphSAGE on the 17-class
GothamDataset2025 10s multigraph splits under identical hyperparameters
(epochs=30, seed=42, lr=2.5e-3, wd=5e-5, CosineAnnealingLR, focal gamma=1.5, alpha=0.35).
"""

import os
import sys
import json
import pickle
import argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.anchorids import AnchorIDS, precompute_edge_descriptors
from models.baselines import EdgeMLP, EGraphSAGE
from models.loss import ContinuousPowerLawFocalLoss
from engine.data_loader import GpuSplitStore, build_edge_capped_slices, compute_metrics, DEVICE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs_dir", default=os.path.join(ROOT, "datasets", "gotham_10s", "graphs"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", default=None, help="Optional dir to save trained checkpoint (.pt), predictions (.npz), and metrics (.json)")
    args = ap.parse_args()

    cnames = json.load(open(os.path.join(args.graphs_dir, "class_names.json")))["class_names"]
    C = len(cnames)
    ben_idx = cnames.index("Benign")

    stores = {}
    tr_counts = torch.zeros(C, dtype=torch.long)
    for sp in ["train", "val", "test"]:
        gs = pickle.load(open(os.path.join(args.graphs_dir, f"{sp}_graphs.pkl"), "rb"))
        n_off, e_off = 0, 0
        xs, srcs, dsts, eas, ys, ngids, egids = [], [], [], [], [], [], []
        n_ptr, e_ptr = [0], [0]
        g_id = 0
        for g in gs:
            N, E = g.x.size(0), g.edge_index.size(1)
            if E == 0:
                continue
            y_vec = g.edge_y if hasattr(g, "edge_y") else g.y
            xs.append(g.x)
            srcs.append(g.edge_index[0] + n_off)
            dsts.append(g.edge_index[1] + n_off)
            eas.append(g.edge_attr)
            ys.append(y_vec)
            ngids.append(torch.full((N,), g_id, dtype=torch.long))
            egids.append(torch.full((E,), g_id, dtype=torch.long))
            if sp == "train":
                tr_counts += torch.bincount(y_vec, minlength=C)
            n_off += N
            e_off += E
            g_id += 1
            n_ptr.append(n_off)
            e_ptr.append(e_off)
        fx = torch.cat(xs).to(DEVICE, dtype=torch.bfloat16)
        gei = torch.stack([torch.cat(srcs), torch.cat(dsts)], dim=0).to(DEVICE)
        fea = torch.cat(eas).to(DEVICE)
        sd, pidx, nea = precompute_edge_descriptors(fea)
        stores[sp] = GpuSplitStore(
            fx, gei, nea.bfloat16(), torch.cat(ys).to(DEVICE),
            torch.cat(ngids), torch.cat(egids),
            torch.tensor(n_ptr, dtype=torch.long), torch.tensor(e_ptr, dtype=torch.long),
            static_desc=sd.bfloat16(), proto_idx=pidx,
        )

    tr_sl = build_edge_capped_slices(stores["train"].edge_ptr, max_graphs=64, max_edges=28000)
    va_sl = build_edge_capped_slices(stores["val"].edge_ptr, max_graphs=64, max_edges=120000)
    te_sl = build_edge_capped_slices(stores["test"].edge_ptr, max_graphs=64, max_edges=120000)

    print(f"\n=== Independent 6th External Dataset: GothamDataset2025 (C={C}, epochs={args.epochs}, seed={args.seed}) ===")
    for mname in ["AnchorIDS", "Edge-MLP", "E-GraphSAGE"]:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if mname == "AnchorIDS":
            model = AnchorIDS(num_classes=C, benign_idx=ben_idx, bidir_gat=True).to(DEVICE)
        elif mname == "Edge-MLP":
            model = EdgeMLP(node_dim=8, edge_dim=15, num_classes=C).to(DEVICE)
        else:
            model = EGraphSAGE(edge_dim=15, num_classes=C).to(DEVICE)

        n_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
        crit = ContinuousPowerLawFocalLoss(tr_counts, alpha=0.35, gamma=1.5, min_clip=0.25, max_clip=12.0).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-4)

        best_f1, best_state = -1.0, None
        for _ in range(1, args.epochs + 1):
            model.train()
            hp = None
            for g0, g1 in tr_sl:
                bv, y, eb, ne, _ = stores["train"].slice_batch(g0, g1)
                if ne == 0:
                    continue
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if mname == "AnchorIDS":
                        lg, _, gt, _, hp = model.forward_flow(bv.x, bv.edge_index, bv.edge_attr, batch_nodes=bv.batch, edge_batch=eb, h_prev=hp, static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1 - g0))
                        loss = crit(lg.float(), y) + model.gate_w * (gt.float().mean() - 0.5) ** 2 + model.ortho_w * model.last_ortho_reg
                        hp = hp.detach() if hp is not None else None
                    else:
                        lg = model(bv.x, bv.edge_index, bv.edge_attr)
                        loss = crit(lg.float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()

            model.eval()
            hp = None
            conf = torch.zeros((C, C), device=DEVICE, dtype=torch.long)
            with torch.no_grad():
                for g0, g1 in va_sl:
                    bv, y, eb, ne, _ = stores["val"].slice_batch(g0, g1)
                    if ne == 0:
                        continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if mname == "AnchorIDS":
                            lg, _, _, _, hp = model.forward_flow(bv.x, bv.edge_index, bv.edge_attr, batch_nodes=bv.batch, edge_batch=eb, h_prev=hp, static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1 - g0))
                        else:
                            lg = model(bv.x, bv.edge_index, bv.edge_attr)
                    idx = y * C + lg.argmax(-1)
                    conf.view(-1).index_add_(0, idx, torch.ones_like(idx, dtype=torch.long))
            tp = conf.diag().float()
            pr = tp / (conf.sum(0).float() + 1e-8)
            rc = tp / (conf.sum(1).float() + 1e-8)
            vf1 = (2 * pr * rc / (pr + rc + 1e-8)).mean().item()
            if vf1 > best_f1:
                best_f1 = vf1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        hp = None
        ys_t, ps_t, pr_t = [], [], []
        with torch.no_grad():
            for g0, g1 in te_sl:
                bv, y, eb, ne, _ = stores["test"].slice_batch(g0, g1)
                if ne == 0:
                    continue
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if mname == "AnchorIDS":
                        lg, _, _, _, hp = model.forward_flow(bv.x, bv.edge_index, bv.edge_attr, batch_nodes=bv.batch, edge_batch=eb, h_prev=hp, static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1 - g0))
                    else:
                        lg = model(bv.x, bv.edge_index, bv.edge_attr)
                ys_t.append(y.cpu().numpy())
                ps_t.append(lg.argmax(-1).cpu().numpy())
                pr_t.append(torch.softmax(lg.float(), dim=-1).cpu().numpy())
        m = compute_metrics(np.concatenate(ys_t), np.concatenate(ps_t), C, cnames, ben_idx, np.concatenate(pr_t))
        print(f"  {mname:14s} ({n_p:6,d}p) | Acc={m['flow_acc']*100:5.2f}% | Macro-F1={m['macro_f1']*100:5.2f}% | FAR={m['far_fpr']*100:5.2f}% | Bin-AUC={m['auc_roc']*100:6.2f}%")
        if args.save_dir:
            os.makedirs(args.save_dir, exist_ok=True)
            slug = mname.lower().replace("-", "_")
            torch.save({"model_state_dict": best_state, "model": mname, "seed": args.seed, "num_classes": C, "class_names": cnames}, os.path.join(args.save_dir, f"gotham_{slug}_seed{args.seed}.pt"))
            np.savez_compressed(os.path.join(args.save_dir, f"gotham_{slug}_seed{args.seed}_preds.npz"), y_true=np.concatenate(ys_t), y_pred=np.concatenate(ps_t), y_prob=np.concatenate(pr_t))
            with open(os.path.join(args.save_dir, f"gotham_{slug}_seed{args.seed}_metrics.json"), "w", encoding="utf-8") as mf:
                json.dump(m, mf, indent=2)


if __name__ == "__main__":
    main()
