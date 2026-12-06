"""
Protocol 2 (Uncapped Walk-Forward Prequential) for Classical ML Baselines
========================================================================
Runs the exact same 259 1-hour blocks (Train 29m | Purge 1m | Val 14m | Purge 1m | Test 15m)
with per-block zero-leakage Z-score normalization and deduplicated replay buffer
(replay_per_class=8) for 6 supervised classical models:
  XGBoost (GPU), LightGBM, CatBoost (GPU), RandomForest (GPU), DecisionTree, LogisticRegression (GPU).
"""

import os
import sys
import gc
import json
import time
import warnings
from collections import defaultdict
import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score, average_precision_score
from xgboost import XGBClassifier, XGBRFClassifier
from lightgbm import LGBMClassifier, early_stopping
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from walk_forward_eval import DATASET_DIRS, load_blocks, atomic_save

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UNCAPPED_ROOT = os.path.join(os.path.dirname(ROOT), "MC-STGAT-IDS-Uncapped", "datasets")
CLASSICAL_MODELS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "DecisionTree", "LogisticRegression"]


def make_power_law_weights(y: np.ndarray, num_classes: int, alpha: float = 0.35, min_c: float = 0.25, max_c: float = 12.0):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = counts > 0
    max_cnt = counts[present].max() if present.any() else 1.0
    cw = np.ones(num_classes, dtype=np.float64)
    cw[present] = np.clip((max_cnt / counts[present]) ** alpha, min_c, max_c)
    return cw[y]


def concat_edges(graphs, e_mean: torch.Tensor, e_std: torch.Tensor):
    es = torch.cat([g.edge_attr.float() for g in graphs], dim=0)
    ys = torch.cat([g.y.long() for g in graphs], dim=0)
    X = ((es - e_mean) / e_std).numpy()
    return X, ys.numpy()


def run_dataset(ds_name: str, seed: int = 42, replay_per_class: int = 8):
    gdir = os.path.join(UNCAPPED_ROOT, DATASET_DIRS[ds_name], "graphs")
    if not os.path.exists(gdir):
        gdir = os.path.join(ROOT, "datasets", DATASET_DIRS[ds_name], "graphs")

    blocks, class_names, benign_idx = load_blocks(ds_name, data_dir=gdir)
    C = len(class_names)
    print(f"\n=== Protocol 2 Classical Walk-Forward: {ds_name} | C={C} | blocks={len(blocks)} ===", flush=True)

    # Online Z-score running stats on raw edge_attr (exact equivalent to concatenating past_all_graphs + b_tr)
    run_count = 0
    run_sum = torch.zeros(15, dtype=torch.float64)
    run_sq = torch.zeros(15, dtype=torch.float64)

    replay_by_cls = defaultdict(list)
    chrono_counter = 0

    pooled_true = {m: [] for m in CLASSICAL_MODELS}
    pooled_pred = {m: [] for m in CLASSICAL_MODELS}
    pooled_prob = {m: [] for m in CLASSICAL_MODELS}
    block_f1s = {m: [] for m in CLASSICAL_MODELS}

    t0_ds = time.perf_counter()
    for b_idx, (bid, b_tr, b_va, b_te) in enumerate(blocks):
        # 1. Replay selection (exact walk_forward_eval.py logic)
        seen_ids = set()
        replay_pairs = []
        for _, glist in sorted(replay_by_cls.items(), key=lambda kv: len(kv[1])):
            picked = 0
            for cid, g in reversed(glist):
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    replay_pairs.append((cid, g))
                    picked += 1
                    if picked >= replay_per_class:
                        break
        replay_pairs.sort(key=lambda pair: pair[0])
        train_graphs = [g for _, g in replay_pairs] + b_tr

        # 2. Zero-leakage per-block Z-score stats on past_all + b_tr
        b_tr_ea = torch.cat([g.edge_attr.float() for g in b_tr], dim=0).double()
        tmp_cnt = run_count + b_tr_ea.size(0)
        tmp_sum = run_sum + b_tr_ea.sum(dim=0)
        tmp_sq = run_sq + (b_tr_ea ** 2).sum(dim=0)
        e_mean = (tmp_sum / max(1, tmp_cnt)).float()
        e_var = (tmp_sq / max(1, tmp_cnt) - (tmp_sum / max(1, tmp_cnt)) ** 2).clamp(min=1e-10)
        e_std = e_var.sqrt().clamp(min=1e-5).float()

        X_tr, y_tr = concat_edges(train_graphs, e_mean, e_std)
        X_va, y_va = concat_edges(b_va, e_mean, e_std)
        X_te, y_te = concat_edges(b_te, e_mean, e_std)

        present_tr = np.unique(y_tr)
        lut = np.full(C, -1, dtype=np.int64)
        C_tr = len(present_tr)
        lut[present_tr] = np.arange(C_tr, dtype=np.int64)
        y_tr_m = lut[y_tr]
        va_mask = lut[y_va] >= 0
        X_va_m = X_va[va_mask]
        y_va_m = lut[y_va[va_mask]]
        sw_tr = make_power_law_weights(y_tr_m, C_tr)

        def scatter_probs(probs_m: np.ndarray) -> np.ndarray:
            if C_tr == C:
                return probs_m
            full = np.zeros((probs_m.shape[0], C), dtype=np.float32)
            k = min(probs_m.shape[1], C_tr)
            full[:, present_tr[:k]] = probs_m[:, :k]
            return full

        def fast_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
            cm = np.bincount(yt * C + yp, minlength=C * C).reshape(C, C)
            tp = np.diag(cm).astype(np.float64)
            fp = cm.sum(axis=0) - tp
            fn = cm.sum(axis=1) - tp
            denom = 2 * tp + fp + fn
            f1s = np.where(denom > 0, 2 * tp / np.maximum(denom, 1.0), 0.0)
            present_any = (cm.sum(axis=1) + cm.sum(axis=0)) > 0
            return float(f1s[present_any].mean() * 100.0) if present_any.any() else 0.0

        def record_eval(mname: str, probs: np.ndarray):
            pred = probs.argmax(axis=1)
            atk_prob = 1.0 - probs[:, benign_idx]
            pooled_true[mname].append(y_te)
            pooled_pred[mname].append(pred)
            pooled_prob[mname].append(atk_prob)
            block_f1s[mname].append(fast_macro_f1(y_te, pred))

        if C_tr <= 1:
            # Degenerate single-class training block
            for mname in CLASSICAL_MODELS:
                probs = np.zeros((len(X_te), C), dtype=np.float32)
                probs[:, int(present_tr[0])] = 1.0
                record_eval(mname, probs)
        else:
            use_val = len(X_va_m) > 0 and len(np.unique(y_va_m)) >= 2
            # 1. XGBoost (GPU)
            xgb_metric = "logloss" if C_tr == 2 else "mlogloss"
            xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", device="cuda", random_state=seed, eval_metric=xgb_metric, early_stopping_rounds=15 if use_val else None)
            if use_val:
                xgb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=[(X_va_m, y_va_m)], verbose=False)
            else:
                xgb.fit(X_tr, y_tr_m, sample_weight=sw_tr, verbose=False)
            record_eval("XGBoost", scatter_probs(xgb.predict_proba(X_te)))
            del xgb

            # 2. LightGBM
            lgbm = LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=63, n_jobs=-1, random_state=seed, verbose=-1)
            if use_val:
                lgbm.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=[(X_va_m, y_va_m)], callbacks=[early_stopping(15, verbose=False)])
            else:
                lgbm.fit(X_tr, y_tr_m, sample_weight=sw_tr)
            record_eval("LightGBM", scatter_probs(lgbm.predict_proba(X_te)))
            del lgbm

            # 3. CatBoost (GPU)
            cb = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.12, border_count=64, gpu_ram_part=0.8, task_type="GPU", random_seed=seed, verbose=0)
            try:
                if use_val:
                    cb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=(X_va_m, y_va_m), early_stopping_rounds=15)
                else:
                    cb.fit(X_tr, y_tr_m, sample_weight=sw_tr)
            except Exception:
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                cb = CatBoostClassifier(iterations=60, depth=5, learning_rate=0.15, task_type="CPU", thread_count=-1, random_seed=seed, verbose=0)
                cb.fit(X_tr, y_tr_m, sample_weight=sw_tr)
            record_eval("CatBoost", scatter_probs(cb.predict_proba(X_te)))
            del cb

            # 4. RandomForest (GPU)
            rf = XGBRFClassifier(n_estimators=50, max_depth=14, subsample=0.8, colsample_bynode=0.8, tree_method="hist", device="cuda", random_state=seed)
            rf.fit(X_tr, y_tr_m, sample_weight=sw_tr)
            record_eval("RandomForest", scatter_probs(rf.predict_proba(X_te)))
            del rf

            # 5. DecisionTree (1-tree GPU histogram CART via XGBoost)
            dt = XGBClassifier(n_estimators=1, max_depth=16, learning_rate=1.0, subsample=1.0, colsample_bytree=1.0, tree_method="hist", device="cuda", random_state=seed)
            dt.fit(X_tr, y_tr_m, sample_weight=sw_tr, verbose=False)
            record_eval("DecisionTree", scatter_probs(dt.predict_proba(X_te)))
            del dt

            # 6. LogisticRegression (GPU PyTorch, zero redundant empty_cache)
            torch.manual_seed(seed)
            Xg = torch.from_numpy(X_tr).to(DEVICE, non_blocking=True)
            yg = torch.from_numpy(y_tr_m).to(DEVICE, non_blocking=True)
            swg = torch.from_numpy(sw_tr.astype(np.float32)).to(DEVICE, non_blocking=True)
            lrm = torch.nn.Linear(X_tr.shape[1], C_tr).to(DEVICE)
            opt = torch.optim.AdamW(lrm.parameters(), lr=0.05, weight_decay=1e-4)
            bs = 131072
            for _ in range(20):
                perm = torch.randperm(Xg.size(0), device=DEVICE)
                for i in range(0, Xg.size(0), bs):
                    ib = perm[i:i+bs]
                    opt.zero_grad(set_to_none=True)
                    lv = torch.nn.functional.cross_entropy(lrm(Xg[ib]), yg[ib], reduction="none")
                    ((lv * swg[ib]).mean()).backward(); opt.step()
            Xteg = torch.from_numpy(X_te).to(DEVICE, non_blocking=True)
            with torch.no_grad():
                pl = [torch.softmax(lrm(Xteg[i:i+bs]), dim=-1) for i in range(0, Xteg.size(0), bs)]
                probs = scatter_probs(torch.cat(pl, dim=0).cpu().numpy())
            del Xg, yg, swg, Xteg, lrm
            record_eval("LogisticRegression", probs)

        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == len(blocks):
            print(f"  [{ds_name}] block {b_idx+1:2d}/{len(blocks)} | XGB={block_f1s['XGBoost'][-1]:5.1f}% | LGBM={block_f1s['LightGBM'][-1]:5.1f}% | DT={block_f1s['DecisionTree'][-1]:5.1f}% ({time.perf_counter()-t0_ds:.1f}s)", flush=True)

        # 3. Post-test: update online Z-score & replay buffer
        for g in (b_tr + b_va + b_te):
            ea_d = g.edge_attr.float().double()
            run_count += ea_d.size(0)
            run_sum += ea_d.sum(dim=0)
            run_sq += (ea_d ** 2).sum(dim=0)
            cid = chrono_counter
            chrono_counter += 1
            for c in torch.unique(g.y).tolist():
                if c != benign_idx:
                    replay_by_cls[c].append((cid, g))

    ds_summary = {}
    for m in CLASSICAL_MODELS:
        yt = np.concatenate(pooled_true[m])
        yp = np.concatenate(pooled_pred[m])
        ypr = np.concatenate(pooled_prob[m])
        is_ben = (yt == benign_idx)
        pred_atk = (yp != benign_idx)
        fp = int((pred_atk & is_ben).sum())
        tn = int((~pred_atk & is_ben).sum())
        y_bin = (~is_ben).astype(np.int64)
        ds_summary[m] = {
            "pooled_macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
            "pooled_acc": float(accuracy_score(yt, yp) * 100.0),
            "pooled_far": float(fp / max(1, fp + tn) * 100.0),
            "pooled_roc_auc": float(roc_auc_score(y_bin, ypr) * 100.0) if len(np.unique(y_bin)) > 1 else float("nan"),
            "pooled_pr_auc": float(average_precision_score(y_bin, ypr) * 100.0) if len(np.unique(y_bin)) > 1 else float("nan"),
            "per_block_mean_f1": float(np.mean(block_f1s[m])),
            "per_block_std_f1": float(np.std(block_f1s[m])),
            "total_test_flows": int(len(yt)),
        }
        print(f"  => {m:18s} | Pooled F1={ds_summary[m]['pooled_macro_f1']:6.2f}% | Acc={ds_summary[m]['pooled_acc']:6.2f}% | FAR={ds_summary[m]['pooled_far']:5.2f}%", flush=True)
    return ds_summary


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    suffix = "" if args.seed == 42 else f"_seed{args.seed}"
    out_path = os.path.join(ROOT, "results", f"walk_forward_classical_results{suffix}.json")
    all_res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for ds_name in DATASET_DIRS.keys():
        if ds_name in all_res:
            print(f"[SKIP] {ds_name} already in {out_path}")
            continue
        all_res[ds_name] = run_dataset(ds_name, seed=args.seed, replay_per_class=8)
        atomic_save(all_res, out_path)
    print(f"\nSaved Protocol 2 Classical Walk-Forward results -> {out_path}")


if __name__ == "__main__":
    main()
