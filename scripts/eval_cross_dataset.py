"""
eval_cross_dataset.py
=====================
Zero-shot cross-dataset binary (Benign vs. Attack) transfer matrix across all 5 datasets.
Loads saved seed=42 checkpoints and evaluates each model on the test split of every dataset.
"""

import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.anchorids import AnchorIDS
from engine.data_loader import load_and_pack_dataset, build_edge_capped_slices, DATASET_CONFIGS, DEVICE

DATASETS = ["Edge-IIoTset", "NF-UNSW-NB15", "NF-BoT-IoT", "NF-ToN-IoT", "NF-CSE-CIC-IDS2018"]


def main():
    # Preload test splits
    test_data = {}
    for ds in DATASETS:
        cfg = DATASET_CONFIGS[ds]
        stores, C, _, ben_idx, _ = load_and_pack_dataset(ds, cfg)
        te_st = stores["test"]
        sl = build_edge_capped_slices(te_st.edge_ptr, max_graphs=cfg.get("max_graphs", 512), max_edges=cfg.get("max_edges", 28000))
        test_data[ds] = (te_st, sl, C, ben_idx, cfg.get("max_edges", 28000) <= 32000)

    print("\n=== ZERO-SHOT CROSS-DATASET BINARY TRANSFER (Train Dataset -> Test Dataset) ===")
    print(f"{'Source -> Target':<40} | {'Bin F1':>7} | {'Bin Acc':>7} | {'FAR':>7} | {'ROC-AUC':>7}")
    print("-" * 80)

    for src_ds in DATASETS:
        _, _, src_C, src_ben, src_bidir = test_data[src_ds]
        ckpt_path = os.path.join(ROOT, "checkpoints", "3seed", f"anchorids_{src_ds.lower().replace('-', '_')}_seed42.pt")
        model = AnchorIDS(num_classes=src_C, benign_idx=src_ben, bidir_gat=src_bidir).to(DEVICE)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
        sd = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        for k in list(sd.keys()):
            if k.startswith("temporal_adapter.gru.") and not k.endswith("_l0"):
                sd[k + "_l0"] = sd.pop(k)
        model.load_state_dict(sd)
        model.eval()

        for tgt_ds in DATASETS:
            te_st, sl, _, tgt_ben, _ = test_data[tgt_ds]
            all_y, all_p, all_prob = [], [], []
            hp = None
            with torch.no_grad():
                for g0, g1 in sl:
                    bv, y, eb, ne, _ = te_st.slice_batch(g0, g1)
                    if ne == 0:
                        continue
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg, _, _, _, hp = model.forward_flow(
                            bv.x, bv.edge_index, bv.edge_attr,
                            batch_nodes=bv.batch, edge_batch=eb, h_prev=hp,
                            static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1 - g0),
                        )
                    probs = F.softmax(lg.float(), dim=-1)
                    atk_prob = 1.0 - probs[:, src_ben]
                    pred_atk = (lg.argmax(dim=-1) != src_ben).long()
                    true_atk = (y != tgt_ben).long()
                    all_y.append(true_atk.cpu().numpy())
                    all_p.append(pred_atk.cpu().numpy())
                    all_prob.append(atk_prob.cpu().numpy())

            yt = np.concatenate(all_y)
            yp = np.concatenate(all_p)
            ypr = np.concatenate(all_prob)
            is_ben = (yt == 0)
            fp = int(((yp == 1) & is_ben).sum())
            tn = int(((yp == 0) & is_ben).sum())
            far = fp / max(1, fp + tn) * 100.0
            bf1 = f1_score(yt, yp, average="binary", zero_division=0) * 100.0
            bacc = accuracy_score(yt, yp) * 100.0
            auc = roc_auc_score(yt, ypr) * 100.0 if len(np.unique(yt)) > 1 else float("nan")
            tag = "*" if src_ds == tgt_ds else " "
            print(f"{tag} {src_ds:<18} -> {tgt_ds:<18} | {bf1:6.2f}% | {bacc:6.2f}% | {far:6.2f}% | {auc:6.2f}%")
        print("-" * 80)


if __name__ == "__main__":
    main()
