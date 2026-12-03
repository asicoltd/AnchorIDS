"""
train_anchorids.py
==================
1-Click Training and Evaluation Pipeline for AnchorIDS (Nano-UltraLite Champion).
Trains AnchorIDS on any or all 5 benchmark NetFlow corpora using optimal line-rate
hyperparameters discovered in extensive empirical validation.

Usage:
  python train_anchorids.py --dataset Edge-IIoTset
  python train_anchorids.py --all
  python train_anchorids.py --dataset NF-UNSW-NB15 --epochs 30 --lr 1.5e-3
"""

import os
import sys
import gc
import time
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(line_buffering=True)
if hasattr(sys.stderr, 'reconfigure'): sys.stderr.reconfigure(line_buffering=True)

# Add repo root to import path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from models.anchorids import AnchorIDS
from models.loss import ContinuousPowerLawFocalLoss
from engine.data_loader import (
    load_and_pack_dataset, build_edge_capped_slices,
    compute_metrics, DATASET_CONFIGS, DEVICE
)

CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_single_dataset(ds_name: str, args):
    set_seed(args.seed)
    ds_cfg = DATASET_CONFIGS[ds_name]
    
    print("\n" + "=" * 80)
    print(f" TRAINING ANCHORIDS (NANO-ULTRALITE) ON {ds_name.upper()}")
    print("=" * 80)
    
    stores, num_classes, class_names, benign_idx, counts = load_and_pack_dataset(ds_name, ds_cfg)
    
    tr_store = stores['train']
    va_store = stores['val']
    te_store = stores['test']
    
    max_edges = ds_cfg.get('max_edges', 28000)
    max_graphs = ds_cfg.get('max_graphs', 512)
    tr_slices = build_edge_capped_slices(tr_store.edge_ptr, max_graphs=max_graphs, max_edges=max_edges)
    va_slices = build_edge_capped_slices(va_store.edge_ptr, max_graphs=max_graphs, max_edges=max_edges)
    te_slices = build_edge_capped_slices(te_store.edge_ptr, max_graphs=max_graphs, max_edges=max_edges)
    
    if args.dry_run:
        tr_slices = tr_slices[:2]
        va_slices = va_slices[:2]
        te_slices = te_slices[:2]
        epochs = 2
    else:
        epochs = args.epochs if args.epochs is not None else ds_cfg.get('epochs', 30)
        
    lr = args.lr if args.lr is not None else ds_cfg.get('optimal_lr', 1.5e-3)
    weight_decay = args.weight_decay if args.weight_decay is not None else ds_cfg.get('weight_decay', 1e-4)
    gamma = args.gamma if args.gamma is not None else ds_cfg.get('gamma', 1.5)
    alpha = ds_cfg.get('alpha', 0.35)
    max_clip = ds_cfg.get('max_clip', 12.0)
    
    model = AnchorIDS(num_classes=num_classes, benign_idx=benign_idx, bidir_gat=(max_edges <= 32000)).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Architecture: AnchorIDS (h=22, head_dim=12, FiLM=8, d_h=6, Kb=3)")
    print(f"  Trainable Parameters: {total_params:,d} ({total_params*4/1024:.1f} KB FP32 / {total_params/1024:.1f} KB INT8)")
    print(f"  Hyperparameters: lr={lr:.1e}, weight_decay={weight_decay:.1e}, gamma={gamma}, alpha={alpha}, max_epochs={epochs}")
    
    crit = ContinuousPowerLawFocalLoss(counts, alpha=alpha, gamma=gamma, min_clip=0.25, max_clip=max_clip).to(DEVICE)
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=True)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    
    best_val_score = -1.0
    best_state = None
    best_ep = 0
    patience = args.patience
    no_improve = 0
    t0 = time.time()
    
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        losses = []
        h_prev = None
        
        # Strict Chronological Traversal (Reviewer 2 Causal Recurrence Restoration)
        for g0, g1 in tr_slices:
            bv, y, eb, ne, _ = tr_store.slice_batch(g0, g1)
            if ne == 0:
                continue
            opt.zero_grad(set_to_none=True)
            num_g = (g1 - g0)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits, z_final, gate, alpha, h_next = model.forward_flow(
                    bv.x, bv.edge_index, bv.edge_attr,
                    batch_nodes=bv.batch, edge_batch=eb,
                    h_prev=h_prev,
                    static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=num_g
                )
                loss = crit(logits.float(), y) + model.gate_w * (gate.float().mean() - 0.5) ** 2
                if model.last_ortho_reg is not None:
                    loss = loss + model.ortho_w * model.last_ortho_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            h_prev = h_next.detach() if h_next is not None else None
            losses.append(loss.item())
        sched.step()
        train_loss = float(np.mean(losses)) if losses else 0.0
        
        # 100% In-VRAM GPU Metric Validation (Zero CPU / PCIe Bottleneck)
        model.eval()
        conf_mat = torch.zeros((num_classes, num_classes), dtype=torch.float32, device=DEVICE)
        h_prev_va = None
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                for g0, g1 in va_slices:
                    bv, y, eb, ne, _ = va_store.slice_batch(g0, g1)
                    if ne == 0:
                        continue
                    num_g = (g1 - g0)
                    logits, z_final, gate, alpha, h_next = model.forward_flow(
                        bv.x, bv.edge_index, bv.edge_attr,
                        batch_nodes=bv.batch, edge_batch=eb,
                        h_prev=h_prev_va,
                        static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=num_g
                    )
                    h_prev_va = h_next.detach() if h_next is not None else None
                    pred = logits.argmax(dim=-1)
                    conf_mat += torch.bincount(y * num_classes + pred, minlength=num_classes**2).reshape(num_classes, num_classes).float()
                    
        tp = conf_mat.diag()
        precision = tp / (conf_mat.sum(0) + 1e-8)
        recall = tp / (conf_mat.sum(1) + 1e-8)
        f1_c = 2 * precision * recall / (precision + recall + 1e-8)
        val_macro_f1 = f1_c.mean().item()
        ep_sec = time.time() - ep_t0
        
        is_best = val_macro_f1 > best_val_score
        marker = " (*)" if is_best else ""
        print(f"  Epoch {ep:2d}/{epochs:2d} | Train Loss: {train_loss:.4f} | Val Macro-F1: {val_macro_f1*100:6.2f}%{marker} | Time: {ep_sec:.1f}s")
        
        if is_best:
            best_val_score = val_macro_f1
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and ep >= 15:
                print(f"  [EARLY STOP] No validation improvement for {patience} epochs.")
                break
                
    train_time = time.time() - t0
    print(f"\n  Training completed in {train_time:.1f}s. Best Epoch: {best_ep} (Val Macro-F1: {best_val_score*100:.2f}%)")
    
    # Save checkpoint
    ckpt_path = os.path.join(CKPT_DIR, f"anchorids_{ds_name.lower().replace('-', '_')}.pt")
    torch.save({
        'model_state_dict': best_state,
        'dataset': ds_name,
        'num_classes': num_classes,
        'class_names': class_names,
        'best_val_f1': best_val_score,
        'best_epoch': best_ep,
        'total_params': total_params
    }, ckpt_path)
    print(f"  Saved best model checkpoint to: {ckpt_path}")
    
    # Final Comprehensive Evaluation on Test Split
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    model.classifier.benign_bias = 0.0

    # Zero-retraining validation calibration of benign_bias in [0.0, 0.50] (Macro-F1 - 0.10 * FAR)
    va_logits_list, va_targets_list = [], []
    h_prev_cal = None
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for g0, g1 in va_slices:
                bv, y, eb, ne, _ = va_store.slice_batch(g0, g1)
                if ne == 0:
                    continue
                logits, _, _, _, h_next = model.forward_flow(
                    bv.x, bv.edge_index, bv.edge_attr,
                    batch_nodes=bv.batch, edge_batch=eb,
                    h_prev=h_prev_cal,
                    static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=(g1 - g0)
                )
                h_prev_cal = h_next.detach() if h_next is not None else None
                va_logits_list.append(logits.float().cpu())
                va_targets_list.append(y.cpu())

    if va_logits_list:
        va_l = torch.cat(va_logits_list)
        va_y = torch.cat(va_targets_list).numpy()
        best_b, best_cal_score = 0.0, -1e9
        for b in np.linspace(0.0, 0.50, 11):
            l_mod = va_l.clone()
            l_mod[:, benign_idx] += float(b)
            mv = compute_metrics(va_y, l_mod.argmax(-1).numpy(), num_classes, class_names, benign_idx)
            sc = mv['macro_f1'] - 0.10 * mv['far_fpr']
            if sc > best_cal_score:
                best_cal_score, best_b = sc, float(b)
        model.classifier.benign_bias = best_b
        print(f"  [VAL CALIBRATION] Auto-selected benign_bias = +{best_b:.2f} (Macro-F1 - 0.10*FAR)")

    print(f"\n  Evaluating Best Model on Held-Out Test Split...")
    
    test_preds = []
    test_targets = []
    test_probs = []
    h_prev_te = None
    
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            for g0, g1 in te_slices:
                bv, y, eb, ne, _ = te_store.slice_batch(g0, g1)
                if ne == 0:
                    continue
                num_g = (g1 - g0)
                logits, z_final, gate, alpha, h_next = model.forward_flow(
                    bv.x, bv.edge_index, bv.edge_attr,
                    batch_nodes=bv.batch, edge_batch=eb,
                    h_prev=h_prev_te,
                    static_desc=bv.static_desc, proto_idx=bv.proto_idx, num_g=num_g
                )
                h_prev_te = h_next.detach() if h_next is not None else None
                probs = F.softmax(logits.float(), dim=-1)
                pred = logits.argmax(dim=-1)
                
                test_preds.append(pred.cpu().numpy())
                test_targets.append(y.cpu().numpy())
                test_probs.append(probs.cpu().numpy())
                
    all_pred = np.concatenate(test_preds)
    all_true = np.concatenate(test_targets)
    all_prob = np.concatenate(test_probs)
    
    metrics = compute_metrics(all_true, all_pred, num_classes, class_names, benign_idx, y_probs=all_prob)
    metrics['best_epoch'] = best_ep
    metrics['train_time_sec'] = train_time
    metrics['dataset'] = ds_name
    metrics['model_params'] = total_params
    
    print("\n" + "-" * 60)
    print(f" TEST EVALUATION RESULTS: {ds_name.upper()}")
    print("-" * 60)
    print(f"  Flow Accuracy:     {metrics['flow_acc']*100:6.2f}%")
    print(f"  Macro-F1:          {metrics['macro_f1']*100:6.2f}%")
    print(f"  Weighted-F1:       {metrics['weighted_f1']*100:6.2f}%")
    print(f"  Binary Accuracy:   {metrics['bin_acc']*100:6.2f}%")
    print(f"  Binary Precision:  {metrics['bin_pre']*100:6.2f}%")
    print(f"  Binary Recall (DR):{metrics['bin_rec']*100:6.2f}%")
    print(f"  False Alarm (FAR): {metrics['far_fpr']*100:6.4f}%")
    print(f"  AUC-ROC:           {metrics['auc_roc']*100:6.2f}%")
    print(f"  PR-AUC:            {metrics['pr_auc']*100:6.2f}%")
    print("-" * 60)
    
    # Save metrics JSON
    metrics_file = os.path.join(RESULTS_DIR, f"anchorids_{ds_name.lower().replace('-', '_')}_metrics.json")
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved test metrics to: {metrics_file}")
    
    del stores, model, best_state
    torch.cuda.empty_cache()
    gc.collect()
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train AnchorIDS (Nano-UltraLite) on NetFlow Corpora")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_CONFIGS.keys()), default=None,
                        help="Specific dataset to train on")
    parser.add_argument("--all", action="store_true", help="Train on all 5 benchmark datasets sequentially")
    parser.add_argument("--epochs", type=int, default=None, help="Override maximum epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--weight_decay", type=float, default=None, help="Override weight decay")
    parser.add_argument("--gamma", type=float, default=None, help="Override focal loss gamma")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dry_run", "--dry-run", action="store_true", help="Quick smoke run with 2 batches and 2 epochs")
    args = parser.parse_args()
    
    if args.all:
        datasets = list(DATASET_CONFIGS.keys())
    elif args.dataset:
        datasets = [args.dataset]
    else:
        print("Please specify --dataset <NAME> or --all. Available datasets:")
        for d in DATASET_CONFIGS.keys():
            print(f"  - {d}")
        sys.exit(1)
        
    all_results = {}
    for ds in datasets:
        all_results[ds] = train_single_dataset(ds, args)
        
    if len(datasets) > 1:
        mean_macro_f1 = np.mean([m['macro_f1'] for m in all_results.values()])
        mean_weighted_f1 = np.mean([m['weighted_f1'] for m in all_results.values()])
        mean_acc = np.mean([m['flow_acc'] for m in all_results.values()])
        print("\n" + "=" * 80)
        print(" ALL-DATASET BENCHMARK SUMMARY FOR ANCHORIDS (NANO-ULTRALITE)")
        print("=" * 80)
        print(f"  Mean Flow Accuracy: {mean_acc*100:.2f}%")
        print(f"  Mean Macro-F1:      {mean_macro_f1*100:.2f}%")
        print(f"  Mean Weighted-F1:   {mean_weighted_f1*100:.2f}%")
        print("=" * 80)


if __name__ == "__main__":
    main()
