# Protocol 1: Capped Chronological 60/20/20 Benchmarks (3 Seeds)

← [Back to README](../README.md) · [Dataset & Split Details](../DATASET.md)

All experiments use **directed multigraphs** grouped into 10-second windows (`E_max <= 25,000` edges/snapshot) and **strict chronological 60% train / 20% validation / 20% test splits** with 60s purge buffers and training-only Z-score normalization (`norm_stats.json`).

![Experimental Protocols: Capped 60/20/20 vs Uncapped Walk-Forward](../assets/chart_dataset_splits.png)

---

## 1. Overall 5-Dataset Comparison (Seeds `42, 1024, 2025`)

![Parameter Efficiency Pareto Frontier](../assets/chart_pareto_efficiency.png)

![Overall 5-Dataset Mean Macro-F1](../assets/chart_overall_macro_f1.png)

![Overall 5-Dataset Mean Flow Accuracy](../assets/chart_overall_accuracy.png)

![Overall 5-Dataset Mean False Alarm Rate](../assets/chart_overall_far.png)

---

## 2. Per-Dataset & Summary Comparison

![Per-Dataset Macro-F1 Comparison](../assets/chart_per_dataset_f1.png)

| Model | Params (`C=5..15`) | `Edge-IIoTset` | `NF-UNSW-NB15` | `NF-BoT-IoT` | `NF-CSE-CIC-IDS2018` | `NF-ToN-IoT` | **5-DS Macro-F1** | **Acc** | **FAR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** | **4,693–4,913** | **74.74%** | 44.53% | **83.79%** | **78.78%** | **83.63%** | **73.09%** | **96.90%** | **8.01%** |
| Edge-MLP | 13,061–13,711 | 71.41% | **45.34%** | 74.75% | 77.86% | 76.56% | 69.18% | 96.26% | 9.60% |
| E-GraphSAGE++ | 80,325–80,975 | 70.47% | 43.04% | 81.56% | 68.71% | 68.00% | 66.35% | 95.69% | 15.17% |
| E-GraphSAGE | 23,685–26,255 | 69.08% | 35.63% | 58.02% | 70.50% | 71.79% | 61.01% | 90.43% | 16.59% |
| TGN-IDS* | 63,398–63,728 | 44.25% | 41.91% | 74.86% | 67.83% | 75.45% | 60.86% | 91.60% | 8.55% |
| Edge-GATv2 | 14,373–14,703 | 57.28% | 36.14% | 64.42% | 66.77% | 76.33% | 60.19% | 91.37% | 15.99% |
| E-ResGAT | 4,256–4,896 | 59.21% | 35.02% | 53.58% | 55.69% | 61.64% | 53.03% | 88.39% | 19.24% |
| 3D-IDS | 37,384–37,714 | 43.42% | 35.07% | 61.64% | 53.96% | 60.77% | 50.97% | 91.62% | 13.11% |
| FeCoGraph | 78,565–78,895 | 46.38% | 27.02% | 59.12% | 61.54% | 51.04% | 49.02% | 87.46% | 25.66% |

---

## 3. AnchorIDS Operational & Detection Metrics (3-Seed Mean)

![AnchorIDS Operational & Detection Metrics](../assets/chart_anchorids_operational.png)

| Dataset | Macro-F1 | Flow Acc | FAR (FPR) | Binary ROC-AUC | Binary PR-AUC | Binary Prec | Binary Rec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Edge-IIoTset` | 74.74% | 97.82% | 2.12% | 99.99% | 100.00% | 99.48% | 99.93% |
| `NF-UNSW-NB15` | 44.53% | 96.59% | 0.07% | 100.00% | 99.97% | 99.27% | 99.72% |
| `NF-BoT-IoT` | 83.79% | 97.61% | 28.92% | 99.05% | 99.99% | 99.74% | 98.52% |
| `NF-CSE-CIC-IDS2018` | 78.78% | 99.26% | 0.10% | 99.02% | 97.86% | 99.26% | 94.82% |
| `NF-ToN-IoT` | 83.63% | 93.20% | 8.86% | 98.91% | 98.60% | 89.08% | 96.37% |
| **5-Dataset Mean** | **73.09%** | **96.90%** | **8.01%** | **99.39%** | **99.28%** | **97.37%** | **97.87%** |

- **3-Seed Stability (`Mean ± Std`):** `Edge-IIoTset`: `74.74 ± 2.12%` | `NF-UNSW-NB15`: `44.53 ± 0.47%` | `NF-BoT-IoT`: `83.79 ± 2.99%` | `NF-CSE-CIC-IDS2018`: `78.78 ± 1.45%` | `NF-ToN-IoT`: `83.63 ± 2.23%`
- **Paired Macro-F1 Significance (Wilcoxon signed-rank, `N = 15`):** `AnchorIDS` outperforms all 8 baselines with $p \le 0.0026$ (`p = 0.0026` vs. `Edge-MLP`; `p = 0.0004` vs. `E-GraphSAGE++`; `p = 0.0001` vs. the remaining 6 baselines) and achieves significantly lower FAR than 6/8 baselines (`p <= 0.0076`).
- **Per-Class F1 Highlights (Best vs. Worst):**
  - `Edge-IIoTset`: `DDoS_ICMP (100.0%)`, `DDoS_TCP (100.0%)` | `Uploading (11.8%)`, `DDoS_HTTP (33.4%)`
  - `NF-UNSW-NB15`: `Benign (100.0%)`, `Generic (75.4%)` | `Worms (0.0%)`, `DoS (0.4%)`
  - `NF-BoT-IoT`: `DoS (99.3%)`, `DDoS (99.1%)` | `Benign (42.8%)`, `Theft (83.9%)`
  - `NF-ToN-IoT`: `Backdoor (99.2%)`, `dos (98.1%)` | `mitm (50.4%)`, `scanning (51.4%)`
  - `NF-CSE-CIC-IDS2018`: `FTP-BruteForce (100.0%)`, `DDOS_attack-HOIC (99.9%)` | `Brute_Force_-Web (9.8%)`, `SQL_Injection (10.9%)`

Full per-seed JSON logs: [results/anchorids_3seed_results.json](../results/anchorids_3seed_results.json) and [results/baselines_3seed_results.json](../results/baselines_3seed_results.json).
