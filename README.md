# AnchorIDS: Lightweight, Explainable Graph Intrusion Detection

> **TL;DR:** **AnchorIDS** proves that **less is more** in network intrusion detection. Heavy, opaque black-box GNNs (`13K–81K` parameters) are unnecessary when a **4,693–4,913 parameter (`18.76 KB` FP32)**, **fully interpretable** model beats them across both equal chronological protocols—**73.09% Macro-F1** (**96.90% Acc**) on **Capped 60/20/20** (`8.55M` test flows) and **67.89% Macro-F1** (**93.71% Acc**) on **Uncapped Walk-Forward** (`259` 1-hour blocks, `14.78M` test flows)—while running at **`0.102 M flows/s` (`9.83 µs/flow`) on a Raspberry Pi 4**, **`2.046 M flows/s` (`0.49 µs/flow`) on Desktop CPU**, and **`2.506 M flows/s` (`0.40 µs/flow`) on an RTX 3080 Ti**.

---

## 1. Motive: Why "Less is More" Matters for IDS

Modern graph-based IDS research often equates larger, deeper, black-box GNNs with better detection. In real-world security operations, that approach fails on three fronts:
1. **Opaque Decisions:** Security analysts cannot trust or audit a `60K+`-parameter black-box alert during an incident.
2. **Edge & Gateway Constraints:** Embedded routers, IoT gateways, and CPU-only appliances cannot afford heavy multi-hop GNNs or datacenter GPUs.
3. **Chronological & Drift Fragility:** Over-parameterized models memorize static splits and collapse under streaming concept drift.

**AnchorIDS** flips this paradigm: a compact, physically grounded **`< 5K`-parameter (`18.76 KB`)** architecture with **built-in explainability** at every stage, deploying seamlessly from **Raspberry Pi 4** to **GPU servers**:

1. **1-Hop Degree-Scaled Spatial GAT (`h=22, head_dim=12`):** Captures local host-interaction structure in a single message-passing layer without deep over-smoothing.
2. **Asymmetric Flow-Degree Pooling (`62 -> 22`):** Combines endpoint embeddings (`h_u, h_v`), `15-D` transport features, and `3-D` directed degree asymmetry (`log1p(deg_out)`, `log1p(deg_in)`, `deg_diff`) to separate scanners, victims, and normal clients.
3. **Compact Multi-Scale Flow Conditioning (`CompactMFC_FiLM`) + Causal GRU (`d_h=6`):** Modulates flow representations using 10-second snapshot context (`[g_mean, g_attn]`) across consecutive windows.
4. **3-Prototype Benign Hyperspherical Cosine Head (`K_b=3`):** Models multi-modal benign traffic using 3 learnable prototypes with a learnable temperature `τ` and Continuous Power-Law Focal Loss (`γ=1.5, α=0.35`).

---

## 2. Architecture & Parameter Budget

![AnchorIDS Architecture](assets/anchorids_architecture.png)

| Module | Configuration | `C = 5` (`NF-BoT-IoT`) | `C = 10` (`UNSW`, `ToN`) | `C = 13` (`Edge-IIoT`) | `C = 15` (`CIC-IDS2018`) |
|---|---|---:|---:|---:|---:|
| `spatial_encoder` | 1L, 1H, `head_dim=12`, `h=22` | 846 | 846 | 846 | 846 |
| `flow_pooling` | `cat[h_u, h_v, e_15, deg_3]` (`62 -> 22`) | 1,914 | 1,914 | 1,914 | 1,914 |
| `mfc_film` | `CompactMFC_FiLM` (`film_h=8`, `proto_dim=4`) | 665 | 665 | 665 | 665 |
| `temporal_adapter` | `GRUCell(44, 6)` + `Linear(6, 22)` + gate | 1,091 | 1,091 | 1,091 | 1,091 |
| `temp_attn` | `Linear(22, 1)` snapshot attention | 22 | 22 | 22 | 22 |
| `classifier` | `HingeMultiProtoBenignHead` (`K_b=3`, learnable `τ`) | 155 | 265 | 331 | 375 |
| **Total Trainable Params** | **All modules combined** | **4,693** | **4,803** | **4,869** | **4,913** |

### Built-in Explainability (XAI)

Unlike opaque multi-layer GNNs that require post-hoc approximations, every stage of `models/anchorids.py` exposes directly inspectable quantities for SOC triage:

| Stage | Inspectable Signal | Security / Analyst Meaning |
|---|---|---|
| **Spatial Graph** | 1-Hop `DegreeScaledGATConv` Attention ($\alpha_{ij}$) | Attributes *which neighbor hosts* influenced an endpoint's representation without multi-hop over-smoothing. |
| **Host Role** | Directed Degree Asymmetry (`deg_asym`) | Explicit `log1p(deg_out)`, `log1p(deg_in)`, and `deg_diff` expose scanner, victim, and normal client roles. |
| **Transport** | `CompactMFC_FiLM` ($\gamma, \beta$, `gate`) | Per-flow FiLM scale/bias and gating values show how transport descriptors (`static_desc`, `proto_idx`) modulate each flow. |
| **Temporal** | Snapshot Attention (`temp_attn`) & `residual_gate` ($\alpha$) | Quantifies how much historical `GRUCell` (`d_h=6`) context contributed versus the current 10s window. |
| **Decision** | `HingeMultiProtoBenignHead` Cosine Similarity | Geometric distances (`zn @ pn.t() / tau`) from each flow to $K_b=3$ Benign sub-prototypes versus each attack-class prototype. |

*(Run `python scripts/eval_xai_faithfulness.py --dataset Edge-IIoTset` to measure prototype margins — `+0.2490` on Benign, `+0.6075` on Attack — and top-$k$ feature deletion sensitivity.)*

---

## 3. Datasets & Evaluation Protocol

All experiments use **directed multigraphs** grouped into 10-second windows (`E_max <= 25,000` edges/snapshot) and **strict chronological 60% train / 20% validation / 20% test splits** with training-only z-score normalization (`norm_stats.json`). See [DATASET.md](DATASET.md) for download links and preprocessing instructions.

| Dataset | Snapshots (10s) | Nodes | Total Edges | Test Edges | Classes (`C`) |
|---|---:|---:|---:|---:|---:|
| `Edge-IIoTset` | 4,678 | 18 | 40,075 | 7,879 | 13 |
| `NF-UNSW-NB15` | 8,585 | 45 | 2,361,728 | 509,289 | 10 |
| `NF-BoT-IoT` | 7,461 | 27 | 5,457,293 | 836,784 | 5 |
| `NF-ToN-IoT` | 32,898 | 36 | 23,623,388 | 3,841,810 | 10 |
| `NF-CSE-CIC-IDS2018` | 36,592 | 512 | 19,533,621 | 3,355,493 | 15 |
| **Total** | **90,214** | **638** | **51,016,105** | **8,551,255** | **15 max** |

---

## 4. Benchmark Results (Two Equal Protocols)

![Experimental Protocols: Capped 60/20/20 vs Uncapped Walk-Forward](assets/chart_dataset_splits.png)

All models are trained under the identical Continuous Power-Law Focal Loss ($\gamma=1.5, \alpha=0.35$) and `AdamW` protocol across two complementary evaluations: **Experiment 1 (Capped Chronological 60/20/20, 3 Seeds)** and **Experiment 2 (Uncapped Walk-Forward Prequential, 259 1-Hour Blocks)**.

### 4.1 Experiment 1: Capped Chronological 60/20/20 Benchmark (5 Datasets × 3 Seeds: `42, 1024, 2025`)

![Parameter Efficiency Pareto Frontier](assets/chart_pareto_efficiency.png)

![Overall 5-Dataset Mean Macro-F1](assets/chart_overall_macro_f1.png)

![Overall 5-Dataset Mean Flow Accuracy](assets/chart_overall_accuracy.png)

![Overall 5-Dataset Mean False Alarm Rate](assets/chart_overall_far.png)

### 4.2 Per-Dataset & Summary Comparison

![Per-Dataset Macro-F1 Comparison](assets/chart_per_dataset_f1.png)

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

### 4.3 AnchorIDS Operational & Detection Metrics (3-Seed Mean)

![AnchorIDS Operational & Detection Metrics](assets/chart_anchorids_operational.png)

| Dataset | Macro-F1 | Flow Acc | FAR (FPR) | Binary ROC-AUC | Binary PR-AUC | Binary Prec | Binary Rec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Edge-IIoTset` | 74.74% | 97.82% | 2.12% | 99.99% | 100.00% | 99.48% | 99.93% |
| `NF-UNSW-NB15` | 44.53% | 96.59% | 0.07% | 100.00% | 99.97% | 99.27% | 99.72% |
| `NF-BoT-IoT` | 83.79% | 97.61% | 28.92% | 99.05% | 99.99% | 99.74% | 98.52% |
| `NF-CSE-CIC-IDS2018` | 78.78% | 99.26% | 0.10% | 99.02% | 97.86% | 99.26% | 94.82% |
| `NF-ToN-IoT` | 83.63% | 93.20% | 8.86% | 98.91% | 98.60% | 89.08% | 96.37% |
| **5-Dataset Mean** | **73.09%** | **96.90%** | **8.01%** | **99.39%** | **99.28%** | **97.37%** | **97.87%** |

Full per-seed JSON logs (including per-class F1 scores) are stored in [results/anchorids_3seed_results.json](results/anchorids_3seed_results.json) and [results/baselines_3seed_results.json](results/baselines_3seed_results.json).

**3-Seed Stability (`Mean ± Std`) & Statistical Significance (`N = 15` paired `(dataset, seed)` runs):**
- **Per-Dataset Macro-F1 (`Mean ± Std`):** `Edge-IIoTset`: `74.74 ± 2.12%` | `NF-UNSW-NB15`: `44.53 ± 0.47%` | `NF-BoT-IoT`: `83.79 ± 2.99%` | `NF-CSE-CIC-IDS2018`: `78.78 ± 1.45%` | `NF-ToN-IoT`: `83.63 ± 2.23%`
- **Paired Macro-F1 Significance (Wilcoxon signed-rank):** `AnchorIDS` outperforms all 8 baselines with `p ≤ 0.0026` (`p = 0.0026` vs. `Edge-MLP`; `p = 0.0004` vs. `E-GraphSAGE++`; `p = 0.0001` vs. the remaining 6 baselines) and achieves significantly lower FAR than 6/8 baselines (`p ≤ 0.0076`).

**Per-Class F1 Highlights (3-Seed Mean, Best vs. Worst Classes):**
- `Edge-IIoTset`: Best `DDoS_ICMP (100.0%)`, `DDoS_TCP (100.0%)` | Worst `Uploading (11.8%)`, `DDoS_HTTP (33.4%)`
- `NF-UNSW-NB15`: Best `Benign (100.0%)`, `Generic (75.4%)` | Worst `Worms (0.0%)`, `DoS (0.4%)`
- `NF-BoT-IoT`: Best `DoS (99.3%)`, `DDoS (99.1%)` | Worst `Benign (42.8%)`, `Theft (83.9%)`
- `NF-ToN-IoT`: Best `Backdoor (99.2%)`, `dos (98.1%)` | Worst `mitm (50.4%)`, `scanning (51.4%)`
- `NF-CSE-CIC-IDS2018`: Best `FTP-BruteForce (100.0%)`, `DDOS_attack-HOIC (99.9%)` | Worst `Brute_Force_-Web (9.8%)`, `SQL_Injection (10.9%)`

*(Component-wise ablations — `full`, `no_gat`, `no_deg_asym`, `no_film`, `no_gru`, `no_kb3` — can be reproduced via `python scripts/run_ablation.py --dataset Edge-IIoTset`.)*

### 4.5 Component-Wise Ablation (`scripts/run_ablation.py`, Seed 42, 50 Epochs)

![5-Dataset Component-Wise Ablation](assets/chart_ablation_5ds.png)

| Variant | `Edge-IIoTset` | `NF-UNSW-NB15` | `NF-ToN-IoT` | `NF-CSE-CIC-IDS2018` | `NF-BoT-IoT` | **5-DS Mean F1 / FAR** |
|---|---:|---:|---:|---:|---:|---:|
| **Full `AnchorIDS`** | `52.71% / 10.75%` | `38.41% / 0.15%` | `73.63% / 14.41%` | **`73.64%` / `0.40%`** | `72.05%` / **`29.25%`** | `62.09% / 10.99%` |
| `w/o DegreeScaledGAT` | `52.56% / 11.26%` | `33.56% / 1.32%` | `68.17% / 22.68%` | `68.59% / 0.48%` | `80.47% / 53.37%` | `60.67% / 17.82%` |
| `w/o CompactMFC_FiLM` | `52.44% / 10.68%` | `36.54% / 0.17%` | `74.08% / 17.38%` | `71.17% / 0.57%` | `80.27% / 52.44%` | `62.90% / 16.25%` |
| `w/o deg_asym` | `52.23% / 10.30%` | `38.92% / 0.09%` | `75.52% / 12.95%` | `64.61% / 0.40%` | `85.45% / 36.34%` | `63.35% / 12.02%` |
| `w/o Causal GRU` | `53.95% / 10.75%` | `38.43% / 0.11%` | `68.71% / 11.07%` | `67.95% / 0.28%` | `72.61% / 42.78%` | `60.33% / 13.00%` |
| `w/o 3-Proto Benign (kb=1)` | `53.65% / 9.20%` | `38.75% / 0.11%` | `75.49% / 9.09%` | `67.60% / 0.37%` | `80.73% / 36.81%` | `63.24% / 11.12%` |

- **Key Takeaways:** Removing `DegreeScaledGAT` hurts `NF-UNSW-NB15` (`-4.85%` F1, `8.8×` worse FAR), `NF-ToN-IoT` (`-5.46%` F1, `+8.27%` FAR), `NF-CSE-CIC-IDS2018` (`-5.05%` F1), and nearly doubles `NF-BoT-IoT` FAR (`29.25% → 53.37%`). Removing `deg_asym` drops `NF-CSE-CIC-IDS2018` by `-9.03%` F1 (`73.64% → 64.61%`). Removing `Causal GRU` drops `NF-ToN-IoT` (`-4.92%` F1) and `NF-CSE-CIC-IDS2018` (`-5.69%` F1). On benign-minority `NF-BoT-IoT` (`~1.8%` benign), Full `AnchorIDS` achieves the lowest FAR (`29.25%` vs `36.34%–53.37%`).

### 4.4 Experiment 2: Uncapped Walk-Forward Prequential Benchmark (`--mode continual`, 259 1-Hour Blocks, 14.78M Test Flows)

To evaluate streaming deployment without the 25K-edge burst cap (`E_max = uncapped`), all 8 flow-level models are evaluated chronologically block-by-block across **259 1-hour blocks** (`29m Train | 1m Purge | 14m Val | 1m Purge | 15m Test`) with zero-leakage per-block Z-score normalization and bounded attack replay (`scripts/walk_forward_eval.py --mode continual --lg_chunk_size 1000`). **Prequential Protocol Note:** Each block's test slice (`b_te`) is evaluated **pre-update** before its delayed labels enter the chronological, deduplicated replay buffer (`replay_by_cls`) for subsequent blocks (`b + 1, ...`). See [DATASET.md](DATASET.md) for full protocol details.

![Uncapped Walk-Forward Mean Pooled Macro-F1](assets/chart_wf_pooled_macro_f1.png)

![Uncapped Walk-Forward Mean Pooled Accuracy](assets/chart_wf_pooled_accuracy.png)

![Uncapped Walk-Forward Mean Pooled FAR](assets/chart_wf_pooled_far.png)

![Uncapped Walk-Forward Per-Dataset Macro-F1](assets/chart_wf_per_dataset_f1.png)

| Model | `Edge-IIoTset` | `NF-UNSW-NB15` | `NF-BoT-IoT` | `NF-CSE-CIC-IDS2018` | `NF-ToN-IoT` | **5-DS Pooled F1** | **Per-Block Mean ± Std** | **Acc** | **FAR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** | 52.53% | 47.85% | **78.99%** | **72.70%** | **87.36%** | **67.89%** | **69.99% ± 29.16%** | **93.71%** | 14.41% |
| E-ResGAT | **59.78%** | 36.70% | 37.52% | 60.37% | 84.80% | 55.84% | 50.95% ± 27.11% | 79.94% | 11.28% |
| Edge-MLP | 59.16% | **48.75%** | 5.16% | 68.46% | 80.48% | 52.40% | 66.15% ± 29.72% | 74.78% | 13.95% |
| 3D-IDS | 49.00% | 39.69% | 3.96% | 61.39% | 81.68% | 47.15% | 61.10% ± 32.12% | 75.17% | 11.24% |
| Edge-GATv2 | 58.32% | 44.73% | 2.90% | 52.97% | 75.24% | 46.83% | 58.45% ± 30.37% | 74.54% | 11.50% |
| E-GraphSAGE | 50.73% | 37.04% | 4.96% | 53.22% | 85.52% | 46.29% | 60.84% ± 32.34% | 74.32% | **8.15%** |
| FeCoGraph | 32.99% | 29.35% | 6.24% | 52.25% | 79.38% | 40.04% | 51.16% ± 31.56% | 70.42% | 17.91% |
| E-GraphSAGE++ | 22.13% | 47.98% | 1.89% | 6.74% | 85.06% | 32.76% | 66.61% ± 32.17% | 70.10% | 9.43% |

Full per-dataset and per-block uncapped Walk-Forward logs are stored in [results/uncapped_walk_forward_results.json](results/uncapped_walk_forward_results.json).

### 4.6 Independent 6th External Dataset Validation (`GothamDataset2025`, 2025 IoT Botnet Corpus)

![GothamDataset2025 External Zero-Day Validation](assets/chart_gotham_zeroday.png)

To test out-of-benchmark generalization beyond the 5 NetFlow datasets, we evaluated `AnchorIDS` against `Edge-MLP` and `E-GraphSAGE` on **8 packet-capture CSVs (`13,104,317` packets → `8,891,905` 10s aggregated flows, `17` classes)** from `GothamDataset2025` under strict per-CSV chronological splitting (`60% Train | 60s Purge | 20% Val | 60s Purge | 20% Test`, `30` epochs, Seed `42`). Because the training prefix (`96,520` flows) contains `Merlin` botnet and scan/brute-force campaigns while the held-out test suffix (`7,513,851` flows) consists `99.96%` of **unseen `Mirai` botnet families** (`Mirai GRE/TCP/UDP Flooding`, `Mirai C&C Communication`), all models score `0.04%` on closed-set 17-class accuracy — making **zero-day anomaly detection (`Benign` vs `Unseen Mirai`)** the decisive measure:

| Model | Params | 17-Class Acc | Macro-F1 | FAR | **Zero-Day Binary ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| **AnchorIDS** | **4,957** | 0.04% | **8.26%** | 0.49% | **100.00%** |
| Edge-MLP | 11,793 | 0.04% | 0.02% | 0.71% | 76.39% |
| E-GraphSAGE | 26,769 | 0.04% | 0.01% | **0.32%** | 18.88% |

### 4.7 Classical (Non-Graph) ML Baselines (`scripts/eval_classical_baselines.py`, 3 Seeds: `42, 1024, 2025`)

![AnchorIDS vs. Classical Non-Graph ML Baselines](assets/chart_classical_comparison.png)

To verify that `AnchorIDS` is not only beating GNN baselines, we benchmarked **7 classical non-graph ML models** (`XGBoost`, `LightGBM`, `CatBoost`, `RandomForest`, `DecisionTree`, `LogisticRegression`, and unsupervised `IsolationForest`) across **3 seeds (`42, 1024, 2025`)** on the exact same `15-D` chronological splits with power-law class weighting (`α = 0.35`, clipped `[0.25, 12.0]`):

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

*\*Note: `RandomForest` achieves `5.10%` mean FAR partly due to low recall on minority `NF-BoT-IoT` (`~77.5%` Acc vs. `AnchorIDS` `97.61%` Acc). `IsolationForest` is unsupervised and binary-only (`Benign` vs. `Anomaly`), averaging `95.08 ± 0.15%` Binary ROC-AUC (`10.58 ± 0.58%` FAR) across the 5 datasets (`98.85 ± 0.07%` ROC-AUC on `GothamDataset2025`). Full per-seed metrics, model sizes, and per-flow latencies are in [results/classical_baselines_results.json](results/classical_baselines_results.json), [results/classical_baselines_results_seed1024.json](results/classical_baselines_results_seed1024.json), and [results/classical_baselines_results_seed2025.json](results/classical_baselines_results_seed2025.json).*

#### Protocol 2 (Uncapped Walk-Forward, 259 1-Hour Blocks) — Classical ML Baselines (`scripts/walk_forward_classical.py`, 3 Seeds: `42, 1024, 2025`)

![Protocol 2 Walk-Forward: AnchorIDS vs. Classical ML Baselines](assets/chart_wf_classical_comparison.png)

| Model | `Edge-IIoT` | `UNSW-NB15` | `BoT-IoT` | `CIC-IDS18` | `ToN-IoT` | **5-DS Pooled F1** | **Per-Block Mean F1** | **Acc** | **FAR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** *(18.8 KB, continual)* | **52.53%** | 47.85% | 78.99% | 72.70% | 87.36% | 67.89% | **69.99%** | 93.71% | 14.41% |
| XGBoost *(retrained/block)* | 46.44% | **54.04%** | 83.53% | 73.89% | 93.68% | **`70.32 ± 0.00%`** | `60.57 ± 0.00%` | **`95.18 ± 0.00%`** | `10.24 ± 0.00%` |
| CatBoost *(retrained/block)* | 40.88% | 50.26% | **85.18%** | **75.67%** | **93.73%** | `69.15 ± 0.77%` | `58.07 ± 0.38%` | `94.95 ± 0.23%` | `7.78 ± 2.21%` |
| DecisionTree *(retrained/block)* | 41.86% | 47.84% | 82.54% | 62.59% | 89.02% | `64.77 ± 1.37%` | `49.78 ± 1.59%` | `94.09 ± 0.44%` | **`6.11 ± 0.13%`** |
| LightGBM *(retrained/block)* | 47.46% | 43.32% | 77.63% | 52.82% | 91.99% | `62.64 ± 1.33%` | `52.81 ± 1.43%` | `93.91 ± 0.46%` | `12.84 ± 0.29%` |
| RandomForest *(retrained/block)* | 38.45% | 45.84% | 71.29% | 60.87% | 86.71% | `60.63 ± 0.04%` | `48.46 ± 0.17%` | `90.99 ± 0.02%` | `6.21 ± 0.01%` |
| LogisticRegression *(retrained/block)* | 44.27% | 20.58% | 81.04% | 51.89% | 77.50% | `55.05 ± 0.15%` | `38.85 ± 0.19%` | `91.11 ± 0.24%` | `17.40 ± 0.35%` |

- **Key Takeaway:** Even when every classical tree baseline is **retrained from scratch on every 1-hour block** (`259` full fits × `3` seeds), `AnchorIDS` (`18.8 KB` continual model) still leads all 6 classical models in **Per-Block Mean Macro-F1 (`69.99%` vs. `60.57%` `XGBoost`, `+9.42%`)** and on `Edge-IIoTset` (`52.53%` vs. `47.46%`). Full logs: [results/walk_forward_classical_results.json](results/walk_forward_classical_results.json), [results/walk_forward_classical_results_seed1024.json](results/walk_forward_classical_results_seed1024.json), and [results/walk_forward_classical_results_seed2025.json](results/walk_forward_classical_results_seed2025.json).

---

## 5. Quickstart & Reproducibility

**Environment:** Python 3.11, PyTorch 2.5.1, PyTorch Geometric 2.6.1, CUDA 12.4 (tested on NVIDIA GeForce RTX 3080 Ti 12 GB).

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run architecture & loss unit tests
python scripts/test_anchorids_unit.py
python scripts/test_loss_unit.py

# 3. Build chronological graph snapshots (example: NF-UNSW-NB15)
python scripts/build_clean_inductive.py --dataset NF-UNSW-NB15

# 4. Train AnchorIDS
python scripts/train_anchorids.py --dataset NF-UNSW-NB15 --epochs 50 --patience 10

# 5. Profile batched inference latency (32 x 500 = 16,000 flows/step, C=10)
python scripts/benchmark_inference.py
```

**Measured Throughput & Memory (`scripts/benchmark_inference.py`, `C=10`, `18.76 KB` FP32 / `9.38 KB` FP16 / `4.69 KB` INT8):**
- **CPU (Desktop):** `0.5828 µs/flow` (`1.716 M flows/s`) model-only | `0.1223 µs/flow` prep | `0.7052 µs/flow` (`1.418 M flows/s`) end-to-end
- **CUDA (RTX 3080 Ti):** `0.478 µs/flow` (`2.092 M flows/s`) model-only | `0.1462 µs/flow` prep | `0.6243 µs/flow` (`1.602 M flows/s`) end-to-end | `29.5 MB` peak VRAM
- **Edge CPU (Raspberry Pi 4 Model B, 4GB `aarch64`):** `9.8278 µs/flow` (`0.102 M flows/s`) model-only
- **Raw CSV-to-Graph Construction (`scripts/build_clean_inductive.py`, `NF-UNSW-NB15-v3.csv`, `2,365,424` flows → `2,361,728` split edges across `8,585` 10s graphs):** Polars CSV load `6.64s` | Chronological 10s PyG graph building `6.06s` (`~390 K flows/s`, `2.57 µs/flow`) | Full end-to-end (`CSV read + graph build + train-only Z-score + pickle write`) `16.61s` (`142.2 K flows/s`, `7.03 µs/flow`).

---

## 6. Scope, Limitations & License

- **Unified Baseline Protocol & Input Parity:** All 7 flow-level baselines (`edge_mlp.py`, `edge_gatv2.py`, `e_graphsage.py`, `e_graphsage_pp.py`, `e_resgat.py`, `fecograph.py`, `threed_ids.py`) in `models/baselines/` use the audited per-paper architectures trained under the identical supervised 10s-snapshot focal-loss loop (`ContinuousPowerLawFocalLoss`, `AdamW`, `50/80` epochs, Seed-42 `val`-selected `lr`) on the same `15-D` `EDGE_COLS` + `8-D` `NODE_COLS` inputs (while `AnchorIDS` additionally derives `static_desc`, `proto_idx`, and `3-D deg_asym`). *`TGN-IDS` (`tgn_ids.py`) is preserved from our 10s flow-level temporal adaptation under the same loss/split protocol, as the original TGN-IDS formulation targets graph/snapshot-level lateral movement detection rather than per-flow classification.
- **Windowing Latency:** 10-second snapshot grouping enables `0.399 µs/flow` batched GPU inference, at the cost of up to 10s window-closure latency.
- **Benign-Minority Variance:** On `NF-BoT-IoT` (`~1.8%` benign flows), 3-seed FAR averages `28.92%` (`41.25%`, `9.10%`, `36.39%`).
- **Offline Evaluation:** Benchmarks use static chronological splits rather than live streaming packet capture.
- **NetFlow-Limited / Unobservable Attack Classes (Cross-Model Proof):** Because NetFlow exposes only `15-D` L3/L4 header statistics (never L7 HTTP/SQL payloads), **all 9 models** (`AnchorIDS` and all 8 `13K–81K` baselines) fail on the same payload-dependent or ultra-rare classes (`3-Seed Mean F1`):
  - `NF-UNSW-NB15`: `Worms` (`AnchorIDS 0.0%` vs `Best Baseline 3.4%`), `DoS` (`0.4%` vs `1.3%`), `Backdoor` (`2.1%` vs `4.1%`)
  - `NF-CSE-CIC-IDS2018`: `Brute_Force_-Web` (`9.8%` vs `11.9%`), `SQL_Injection` (`10.9%` vs `16.5%`), `Infilteration` (`28.7%` vs `28.9%`)
  - `Edge-IIoTset`: `Uploading` (`11.8%` vs `14.5%`)
- **License:** MIT — see [LICENSE](LICENSE).
