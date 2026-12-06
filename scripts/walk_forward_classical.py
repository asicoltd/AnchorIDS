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


def run_dataset(ds_name: str, seeds: list, replay_per_class: int = 8):
    gdir = os.path.join(UNCAPPED_ROOT, DATASET_DIRS[ds_name], "graphs")
    if not os.path.exists(gdir):
        gdir = os.path.join(ROOT, "datasets", DATASET_DIRS[ds_name], "graphs")

    blocks, class_names, benign_idx = load_blocks(ds_name, data_dir=gdir)
    C = len(class_names)
    print(f"\n=== Protocol 2 Classical Walk-Forward: {ds_name} | C={C} | blocks={len(blocks)} | seeds={seeds} ===", flush=True)

    run_count = 0
    run_sum = torch.zeros(15, dtype=torch.float64)
    run_sq = torch.zeros(15, dtype=torch.float64)

    replay_by_cls = defaultdict(list)
    chrono_counter = 0

    pooled_true = {sd: {m: [] for m in CLASSICAL_MODELS} for sd in seeds}
    pooled_pred = {sd: {m: [] for m in CLASSICAL_MODELS} for sd in seeds}
    pooled_prob = {sd: {m: [] for m in CLASSICAL_MODELS} for sd in seeds}
    block_f1s = {sd: {m: [] for m in CLASSICAL_MODELS} for sd in seeds}

    t0_ds = time.perf_counter()
    for b_idx, (bid, b_tr, b_va, b_te) in enumerate(blocks):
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

        use_val = len(X_va_m) > 0 and len(np.unique(y_va_m)) >= 2
        xgb_metric = "logloss" if C_tr == 2 else "mlogloss"

        for seed in seeds:
            def record_eval(mname: str, probs: np.ndarray):
                pred = probs.argmax(axis=1)
                atk_prob = 1.0 - probs[:, benign_idx]
                pooled_true[seed][mname].append(y_te)
                pooled_pred[seed][mname].append(pred)
                pooled_prob[seed][mname].append(atk_prob)
                block_f1s[seed][mname].append(fast_macro_f1(y_te, pred))

            if C_tr <= 1:
                for mname in CLASSICAL_MODELS:
                    probs = np.zeros((len(X_te), C), dtype=np.float32)
                    probs[:, int(present_tr[0])] = 1.0
                    record_eval(mname, probs)
                continue

            # 1. XGBoost (GPU)
            xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist", device="cuda", random_state=seed, eval_metric=xgb_metric, early_stopping_rounds=15 if use_val else None)
            if use_val:
                xgb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=[(X_va_m, y_va_m)], verbose=False)
            else:
                xgb.fit(X_tr, y_tr_m, sample_weight=sw_tr, verbose=False)
            record_eval("XGBoost", scatter_probs(xgb.predict_proba(X_te)))
            del xgb

            # 2. LightGBM (compact max_bin=63, col-wise)
            lgbm = LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=63, max_bin=63, force_col_wise=True, n_jobs=-1, random_state=seed, verbose=-1)
            if use_val:
                lgbm.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=[(X_va_m, y_va_m)], callbacks=[early_stopping(15, verbose=False)])
            else:
                lgbm.fit(X_tr, y_tr_m, sample_weight=sw_tr)
            record_eval("LightGBM", scatter_probs(lgbm.predict_proba(X_te)))
            del lgbm

            # 3. CatBoost (GPU border_count=32)
            cb = CatBoostClassifier(iterations=100, depth=6, learning_rate=0.12, border_count=32, gpu_ram_part=0.8, task_type="GPU", random_seed=seed, verbose=0)
            try:
                if use_val:
                    cb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=(X_va_m, y_va_m), early_stopping_rounds=10)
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

            # 5. DecisionTree (1-tree GPU)
            dt = XGBClassifier(n_estimators=1, max_depth=16, learning_rate=1.0, subsample=1.0, colsample_bytree=1.0, tree_method="hist", device="cuda", random_state=seed)
            dt.fit(X_tr, y_tr_m, sample_weight=sw_tr, verbose=False)
            record_eval("DecisionTree", scatter_probs(dt.predict_proba(X_te)))
            del dt

            # 6. LogisticRegression (GPU PyTorch)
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
            s0 = seeds[0]
            print(f"  [{ds_name}] block {b_idx+1:2d}/{len(blocks)} | XGB={block_f1s[s0]['XGBoost'][-1]:5.1f}% | LGBM={block_f1s[s0]['LightGBM'][-1]:5.1f}% | DT={block_f1s[s0]['DecisionTree'][-1]:5.1f}% ({time.perf_counter()-t0_ds:.1f}s)", flush=True)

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

    out_by_seed = {}
    for seed in seeds:
        ds_summary = {}
        for m in CLASSICAL_MODELS:
            yt = np.concatenate(pooled_true[seed][m])
            yp = np.concatenate(pooled_pred[seed][m])
            ypr = np.concatenate(pooled_prob[seed][m])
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
                "per_block_mean_f1": float(np.mean(block_f1s[seed][m])),
                "per_block_std_f1": float(np.std(block_f1s[seed][m])),
                "total_test_flows": int(len(yt)),
            }
            print(f"  [seed={seed}] {m:18s} | Pooled F1={ds_summary[m]['pooled_macro_f1']:6.2f}% | Acc={ds_summary[m]['pooled_acc']:6.2f}% | FAR={ds_summary[m]['pooled_far']:5.2f}%", flush=True)
        out_by_seed[seed] = ds_summary
    return out_by_seed


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    args = ap.parse_args()
    out_paths = {sd: os.path.join(ROOT, "results", "walk_forward_classical_results.json" if sd == 42 else f"walk_forward_classical_results_seed{sd}.json") for sd in args.seeds}
    all_by_seed = {sd: (json.load(open(out_paths[sd])) if os.path.exists(out_paths[sd]) else {}) for sd in args.seeds}
    for ds_name in DATASET_DIRS.keys():
        todo = [sd for sd in args.seeds if ds_name not in all_by_seed[sd]]
        if not todo:
            print(f"[SKIP] {ds_name} already completed for seeds {args.seeds}")
            continue
        res = run_dataset(ds_name, seeds=todo, replay_per_class=8)
        for sd in todo:
            all_by_seed[sd][ds_name] = res[sd]
            atomic_save(all_by_seed[sd], out_paths[sd])
    print("\nSaved Protocol 2 Classical Walk-Forward results for all requested seeds.")


if __name__ == "__main__":
    main()
