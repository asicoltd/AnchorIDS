# Classical (Non-Graph) ML Baselines (Protocol 1 & Protocol 2, 3 Seeds)

← [Back to README](../README.md)

To verify that `AnchorIDS` is not only beating GNN baselines, we benchmarked **7 classical non-graph ML models** (`XGBoost`, `LightGBM`, `CatBoost`, `RandomForest`, `DecisionTree`, `LogisticRegression`, and unsupervised `IsolationForest`) across **3 seeds (`42, 1024, 2025`)** on the exact same `15-D` chronological splits with power-law class weighting ($\alpha = 0.35$, clipped `[0.25, 12.0]`).

---

## 1. Protocol 1: Capped Chronological 60/20/20 + `GothamDataset2025`

Script: [scripts/eval_classical_baselines.py](../scripts/eval_classical_baselines.py)

![AnchorIDS vs. Classical Non-Graph ML Baselines](../assets/chart_classical_comparison.png)

| Model | Max Size | `Edge-IIoT` | `UNSW-NB15` | `BoT-IoT` | `CIC-IDS18` | `ToN-IoT` | **5-DS Mean F1** | **5-DS Mean FAR** | `Gotham25` Bin-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** | **18.8 KB** | 74.74% | 44.53% | **83.79%** | **78.78%** | **83.63%** | **73.09%** | **8.01%** | **100.00%** (`0.49%` FAR) |
| XGBoost | 6.7 MB | 78.52% | **59.63%** | 69.70% | 65.58% | 80.82% | `70.85 ± 0.00%` | `13.92 ± 0.00%` | `98.99 ± 0.00%` |
| CatBoost | 359.6 MB | 78.24% | 49.97% | 68.21% | 69.07% | 79.48% | `69.00 ± 0.21%` | `14.04 ± 0.02%` | `99.03 ± 0.15%` |
| DecisionTree | 1.5 MB | 72.90% | 54.84% | 67.34% | 69.86% | 79.06% | `68.80 ± 0.01%` | `14.00 ± 0.00%` | `89.55 ± 0.01%` |
| LightGBM | 3.1 MB | 78.64% | 50.10% | 66.16% | 67.39% | 76.84% | `67.83 ± 0.77%` | `13.82 ± 0.03%` | `99.38 ± 0.00%` |
| RandomForest | 129.1 MB | **78.80%** | 48.70% | 62.95% | 66.42% | 68.78% | `65.13 ± 0.09%` | `5.10 ± 0.02%`* | `99.66 ± 0.03%` |
| LogisticRegression | **0.9 KB** | 33.02% | 22.49% | 52.77% | 62.95% | 58.24% | `45.90 ± 1.09%` | `19.91 ± 0.23%` | `83.55 ± 0.07%` |
| IsolationForest *(Benign-only)* | 16.3 MB | — | — | — | — | — | — | `10.58 ± 0.58%` | `98.85 ± 0.07%` |

*\*Note: `RandomForest` achieves `5.10%` mean FAR partly due to low recall on minority `NF-BoT-IoT` (`~77.5%` Acc vs. `AnchorIDS` `97.61%` Acc). `IsolationForest` is unsupervised and binary-only (`Benign` vs. `Anomaly`), averaging `95.08 ± 0.15%` Binary ROC-AUC (`10.58 ± 0.58%` FAR) across the 5 datasets.*

Logs: [classical_baselines_results.json](../results/classical_baselines_results.json), [classical_baselines_results_seed1024.json](../results/classical_baselines_results_seed1024.json), [classical_baselines_results_seed2025.json](../results/classical_baselines_results_seed2025.json).

---

## 2. Protocol 2: Uncapped Walk-Forward (259 1-Hour Blocks, 3 Seeds)

Script: [scripts/walk_forward_classical.py](../scripts/walk_forward_classical.py)

![Protocol 2 Walk-Forward: AnchorIDS vs. Classical ML Baselines](../assets/chart_wf_classical_comparison.png)

| Model | `Edge-IIoT` | `UNSW-NB15` | `BoT-IoT` | `CIC-IDS18` | `ToN-IoT` | **5-DS Pooled F1** | **Per-Block Mean F1** | **Acc** | **FAR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** *(18.8 KB, continual)* | **52.53%** | 47.85% | 78.99% | 72.70% | 87.36% | 67.89% | **69.99%** | 93.71% | 14.41% |
| XGBoost *(retrained/block)* | 46.44% | **54.04%** | 83.53% | 73.89% | 93.68% | **`70.32 ± 0.00%`** | `60.57 ± 0.00%` | **`95.18 ± 0.00%`** | `10.24 ± 0.00%` |
| CatBoost *(retrained/block)* | 40.88% | 50.26% | **85.18%** | **75.67%** | **93.73%** | `69.15 ± 0.77%` | `58.07 ± 0.38%` | `94.95 ± 0.23%` | `7.78 ± 2.21%` |
| DecisionTree *(retrained/block)* | 41.86% | 47.84% | 82.54% | 62.59% | 89.02% | `64.77 ± 1.37%` | `49.78 ± 1.59%` | `94.09 ± 0.44%` | **`6.11 ± 0.13%`** |
| LightGBM *(retrained/block)* | 47.46% | 43.32% | 77.63% | 52.82% | 91.99% | `62.64 ± 1.33%` | `52.81 ± 1.43%` | `93.91 ± 0.46%` | `12.84 ± 0.29%` |
| RandomForest *(retrained/block)* | 38.45% | 45.84% | 71.29% | 60.87% | 86.71% | `60.63 ± 0.04%` | `48.46 ± 0.17%` | `90.99 ± 0.02%` | `6.21 ± 0.01%` |
| LogisticRegression *(retrained/block)* | 44.27% | 20.58% | 81.04% | 51.89% | 77.50% | `55.05 ± 0.15%` | `38.85 ± 0.19%` | `91.11 ± 0.24%` | `17.40 ± 0.35%` |

Even when every classical baseline is **retrained from scratch on every 1-hour block** (`259` full fits × `3` seeds), `AnchorIDS` (`18.8 KB` continual model) still leads all 6 classical models in **Per-Block Mean Macro-F1 (`69.99%` vs. `60.57%` `XGBoost`, `+9.42%`)** and on `Edge-IIoTset` (`52.53%` vs. `47.46%`).

Logs: [walk_forward_classical_results.json](../results/walk_forward_classical_results.json), [walk_forward_classical_results_seed1024.json](../results/walk_forward_classical_results_seed1024.json), [walk_forward_classical_results_seed2025.json](../results/walk_forward_classical_results_seed2025.json).
