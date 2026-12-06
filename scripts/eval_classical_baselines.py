"""
Classical (Non-Graph) Baseline Benchmark for AnchorIDS
======================================================
Evaluates 6 supervised classical models (XGBoost, LightGBM, CatBoost,
Random Forest, Decision Tree, Logistic Regression) + 1 unsupervised
anomaly detector (Isolation Forest) on the exact same Protocol-1
chronological 10s-snapshot splits (15-D flow features) and GothamDataset2025.
"""

import os
import sys
import gc
import json
import time
import pickle
import warnings
import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sklearn.ensemble import IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix
from xgboost import XGBClassifier, XGBRFClassifier
from lightgbm import LGBMClassifier, early_stopping
from catboost import CatBoostClassifier

from engine.data_loader import load_and_pack_dataset, compute_metrics, DATASET_CONFIGS, DEVICE


def make_power_law_weights(y: np.ndarray, num_classes: int, alpha: float = 0.35, min_c: float = 0.25, max_c: float = 12.0):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    present = counts > 0
    max_cnt = counts[present].max() if present.any() else 1.0
    cw = np.ones(num_classes, dtype=np.float64)
    cw[present] = np.clip((max_cnt / counts[present]) ** alpha, min_c, max_c)
    return cw[y]


def extract_xy(store):
    X = store.edge_attr.float().cpu().numpy()
    y = store.targets.cpu().numpy()
    return X, y


def eval_dataset(ds_name: str, ds_cfg: dict, seed: int = 42, datasets_dir: str = None):
    print(f"\n================ {ds_name} ================")
    stores, C, class_names, benign_idx, counts = load_and_pack_dataset(ds_name, ds_cfg, datasets_dir=datasets_dir)
    X_tr, y_tr = extract_xy(stores["train"])
    X_va, y_va = extract_xy(stores["val"])
    X_te, y_te = extract_xy(stores["test"])
    del stores
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Some datasets (e.g., GothamDataset2025) may omit certain classes in train;
    # remap/train on contiguous labels present in train for GBDTs, then scatter probs back to C.
    present_tr = np.unique(y_tr)
    remap = {int(c): i for i, c in enumerate(present_tr)}
    inv_remap = np.array([int(c) for c in present_tr], dtype=np.int64)
    y_tr_m = np.array([remap[int(v)] for v in y_tr], dtype=np.int64)
    va_mask = np.isin(y_va, present_tr)
    X_va_m = X_va[va_mask]
    y_va_m = np.array([remap[int(v)] for v in y_va[va_mask]], dtype=np.int64)
    C_tr = len(present_tr)

    sw_tr = make_power_law_weights(y_tr_m, C_tr)
    results = {}

    def scatter_probs(probs_m: np.ndarray) -> np.ndarray:
        if C_tr == C:
            return probs_m
        full = np.zeros((probs_m.shape[0], C), dtype=np.float32)
        k = min(probs_m.shape[1], len(inv_remap))
        full[:, inv_remap[:k]] = probs_m[:, :k]
        return full

    # 1. XGBoost
    t0 = time.perf_counter()
    xgb = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        tree_method="hist", device="cuda",
        random_state=seed, eval_metric="mlogloss", early_stopping_rounds=20,
    )
    xgb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=[(X_va_m, y_va_m)], verbose=False)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = scatter_probs(xgb.predict_proba(X_te))
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    pred = probs.argmax(axis=1)
    m = compute_metrics(y_te, pred, C, class_names, benign_idx, probs)
    m["train_s"] = round(tr_s, 2); m["inf_us_per_flow"] = round(inf_us, 4)
    m["size_kb"] = round(len(pickle.dumps(xgb)) / 1024.0, 1)
    results["XGBoost"] = m
    print(f"  XGBoost             | F1={m['macro_f1']*100:6.2f}% | Acc={m['flow_acc']*100:6.2f}% | FAR={m['far_fpr']*100:5.2f}% | AUC={m['auc_roc']*100:6.2f}% | {m['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    # 2. LightGBM
    t0 = time.perf_counter()
    lgbm = LGBMClassifier(
        n_estimators=200, learning_rate=0.1, num_leaves=63,
        n_jobs=-1, random_state=seed, verbose=-1,
    )
    lgbm.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=[(X_va_m, y_va_m)], callbacks=[early_stopping(20, verbose=False)])
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = scatter_probs(lgbm.predict_proba(X_te))
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    pred = probs.argmax(axis=1)
    m = compute_metrics(y_te, pred, C, class_names, benign_idx, probs)
    m["train_s"] = round(tr_s, 2); m["inf_us_per_flow"] = round(inf_us, 4)
    m["size_kb"] = round(len(pickle.dumps(lgbm)) / 1024.0, 1)
    results["LightGBM"] = m
    print(f"  LightGBM            | F1={m['macro_f1']*100:6.2f}% | Acc={m['flow_acc']*100:6.2f}% | FAR={m['far_fpr']*100:5.2f}% | AUC={m['auc_roc']*100:6.2f}% | {m['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    del xgb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. CatBoost (GPU with compact border_count=64 so 16M+ rows fit 12GB VRAM)
    t0 = time.perf_counter()
    cb = CatBoostClassifier(
        iterations=200, depth=6, learning_rate=0.1,
        border_count=64, gpu_ram_part=0.85,
        task_type="GPU", random_seed=seed, verbose=0,
    )
    try:
        cb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=(X_va_m, y_va_m), early_stopping_rounds=20)
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cb = CatBoostClassifier(iterations=100, depth=5, learning_rate=0.15, task_type="CPU", thread_count=-1, random_seed=seed, verbose=0)
        cb.fit(X_tr, y_tr_m, sample_weight=sw_tr, eval_set=(X_va_m, y_va_m), early_stopping_rounds=15)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = scatter_probs(cb.predict_proba(X_te))
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    pred = probs.argmax(axis=1)
    m = compute_metrics(y_te, pred, C, class_names, benign_idx, probs)
    m["train_s"] = round(tr_s, 2); m["inf_us_per_flow"] = round(inf_us, 4)
    m["size_kb"] = round(len(pickle.dumps(cb)) / 1024.0, 1)
    results["CatBoost"] = m
    print(f"  CatBoost            | F1={m['macro_f1']*100:6.2f}% | Acc={m['flow_acc']*100:6.2f}% | FAR={m['far_fpr']*100:5.2f}% | AUC={m['auc_roc']*100:6.2f}% | {m['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    # 4. Random Forest (GPU via XGBRFClassifier)
    t0 = time.perf_counter()
    rf = XGBRFClassifier(
        n_estimators=100, max_depth=16, subsample=0.8, colsample_bynode=0.8,
        tree_method="hist", device="cuda", random_state=seed,
    )
    rf.fit(X_tr, y_tr_m, sample_weight=sw_tr)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = scatter_probs(rf.predict_proba(X_te))
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    pred = probs.argmax(axis=1)
    m = compute_metrics(y_te, pred, C, class_names, benign_idx, probs)
    m["train_s"] = round(tr_s, 2); m["inf_us_per_flow"] = round(inf_us, 4)
    m["size_kb"] = round(len(pickle.dumps(rf)) / 1024.0, 1)
    results["RandomForest"] = m
    print(f"  RandomForest (GPU)  | F1={m['macro_f1']*100:6.2f}% | Acc={m['flow_acc']*100:6.2f}% | FAR={m['far_fpr']*100:5.2f}% | AUC={m['auc_roc']*100:6.2f}% | {m['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    # 5. Decision Tree (CART)
    t0 = time.perf_counter()
    dt = DecisionTreeClassifier(max_depth=16, min_samples_leaf=5, random_state=seed)
    dt.fit(X_tr, y_tr_m, sample_weight=sw_tr)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    probs = scatter_probs(dt.predict_proba(X_te))
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    pred = probs.argmax(axis=1)
    m = compute_metrics(y_te, pred, C, class_names, benign_idx, probs)
    m["train_s"] = round(tr_s, 2); m["inf_us_per_flow"] = round(inf_us, 4)
    m["size_kb"] = round(len(pickle.dumps(dt)) / 1024.0, 1)
    results["DecisionTree"] = m
    print(f"  DecisionTree        | F1={m['macro_f1']*100:6.2f}% | Acc={m['flow_acc']*100:6.2f}% | FAR={m['far_fpr']*100:5.2f}% | AUC={m['auc_roc']*100:6.2f}% | {m['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    # 6. Logistic Regression (GPU Multinomial Softmax via PyTorch CUDA)
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    X_tr_g = torch.from_numpy(X_tr).to(DEVICE)
    y_tr_g = torch.from_numpy(y_tr_m).to(DEVICE)
    sw_tr_g = torch.from_numpy(sw_tr.astype(np.float32)).to(DEVICE)
    lr_mod = torch.nn.Linear(X_tr.shape[1], C_tr).to(DEVICE)
    opt = torch.optim.AdamW(lr_mod.parameters(), lr=0.05, weight_decay=1e-4)
    bs = 131072
    n_tr = X_tr_g.size(0)
    for _ in range(30):
        perm = torch.randperm(n_tr, device=DEVICE)
        for i in range(0, n_tr, bs):
            idx_b = perm[i:i+bs]
            opt.zero_grad(set_to_none=True)
            loss_vec = torch.nn.functional.cross_entropy(lr_mod(X_tr_g[idx_b]), y_tr_g[idx_b], reduction="none")
            loss = (loss_vec * sw_tr_g[idx_b]).mean()
            loss.backward(); opt.step()
    tr_s = time.perf_counter() - t0
    X_te_g = torch.from_numpy(X_te).to(DEVICE)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():
        probs_list = [torch.softmax(lr_mod(X_te_g[i:i+bs]), dim=-1) for i in range(0, X_te_g.size(0), bs)]
        probs = scatter_probs(torch.cat(probs_list, dim=0).cpu().numpy())
    torch.cuda.synchronize()
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    del X_tr_g, y_tr_g, sw_tr_g, X_te_g
    pred = probs.argmax(axis=1)
    m = compute_metrics(y_te, pred, C, class_names, benign_idx, probs)
    m["train_s"] = round(tr_s, 2); m["inf_us_per_flow"] = round(inf_us, 4)
    m["size_kb"] = round((lr_mod.weight.numel() + lr_mod.bias.numel()) * 4 / 1024.0, 2)
    results["LogisticRegression"] = m
    print(f"  LogisticReg (GPU)   | F1={m['macro_f1']*100:6.2f}% | Acc={m['flow_acc']*100:6.2f}% | FAR={m['far_fpr']*100:5.2f}% | AUC={m['auc_roc']*100:6.2f}% | {m['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    # 7. Isolation Forest (Unsupervised, trained only on Benign flows)
    t0 = time.perf_counter()
    X_ben = X_tr[y_tr == benign_idx]
    iso = IsolationForest(n_estimators=100, max_samples=min(10000, len(X_ben)), contamination="auto", n_jobs=-1, random_state=seed)
    iso.fit(X_ben)
    tr_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    scores = -iso.decision_function(X_te)
    pred_bin = (iso.predict(X_te) == -1).astype(int)
    inf_us = (time.perf_counter() - t1) * 1e6 / len(X_te)
    y_te_bin = (y_te != benign_idx).astype(int)
    cm = confusion_matrix(y_te_bin, pred_bin, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    auc = float(roc_auc_score(y_te_bin, scores)) if len(np.unique(y_te_bin)) > 1 else 0.0
    prauc = float(average_precision_score(y_te_bin, scores)) if len(np.unique(y_te_bin)) > 1 else 0.0
    m_iso = {
        "far_fpr": far, "auc_roc": auc, "pr_auc": prauc,
        "train_s": round(tr_s, 2), "inf_us_per_flow": round(inf_us, 4),
        "size_kb": round(len(pickle.dumps(iso)) / 1024.0, 1),
    }
    results["IsolationForest"] = m_iso
    print(f"  IsolationForest     | Bin-AUC={auc*100:6.2f}% | PR-AUC={prauc*100:6.2f}% | FAR={far*100:5.2f}% | {m_iso['size_kb']:7.1f} KB | {inf_us:.3f} us/f")

    return results


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed = args.seed

    default_ds_dir = os.path.join(ROOT, "datasets")
    if not os.path.exists(os.path.join(default_ds_dir, "EdgeIIoTset_v13_10m", "graphs")):
        alt_dir = os.path.join(os.path.dirname(ROOT), "MC-STGAT-IDS-V14", "datasets")
        if os.path.exists(alt_dir):
            default_ds_dir = alt_dir

    suffix = "" if seed == 42 else f"_seed{seed}"
    out_path = os.path.join(ROOT, "results", f"classical_baselines_results{suffix}.json")
    all_res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for ds_name, ds_cfg in DATASET_CONFIGS.items():
        if ds_name in all_res:
            print(f"\n[SKIP] {ds_name} already in {out_path}")
            continue
        all_res[ds_name] = eval_dataset(ds_name, ds_cfg, seed=seed, datasets_dir=default_ds_dir)
        with open(out_path, "w") as f:
            json.dump(all_res, f, indent=2)

    gotham_root = r"C:\Users\User\.gemini\antigravity\brain\3cab7cab-eae0-4689-8d81-09331c0fbc8b\scratch"
    gotham_gdir = os.path.join(gotham_root, "gotham_10s", "graphs")
    if "GothamDataset2025" not in all_res and os.path.exists(os.path.join(gotham_gdir, "train_graphs.pkl")):
        # Patch g.y -> g.edge_y in memory if needed for load_and_pack_dataset
        for sp in ["train", "val", "test"]:
            p = os.path.join(gotham_gdir, f"{sp}_graphs.pkl")
            gs = pickle.load(open(p, "rb"))
            if gs and not hasattr(gs[0], "edge_y") and hasattr(gs[0], "y"):
                for g in gs:
                    g.edge_y = g.y
                pickle.dump(gs, open(p, "wb"))
        all_res["GothamDataset2025"] = eval_dataset("GothamDataset2025", {"dir_name": "gotham_10s"}, seed=seed, datasets_dir=gotham_root)
        with open(out_path, "w") as f:
            json.dump(all_res, f, indent=2)

    print(f"\nSaved all classical baseline results -> {out_path}")


if __name__ == "__main__":
    main()
