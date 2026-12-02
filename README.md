# AnchorIDS: Lightweight Spatio-Temporal Graph Intrusion Detection

> **TL;DR:** **AnchorIDS** is a lite model (`< 5K` parameters; `4,693–4,913` weights, `18.76 KB` FP32) for spatio-temporal graph network intrusion detection. Evaluated chronologically across **5 NetFlow/IoT benchmarks** (`51.0M` total flows, `8.55M` test flows) and **3 seeds**, AnchorIDS achieves **73.09% Macro-F1** and **96.90% Flow Accuracy**—outperforming 8 reference IDS baselines (`4.3K–81.0K` parameters) while running at **0.399 µs/flow** (`2.506 M flows/s`) on an RTX 3080 Ti.

---

## 1. Problem & Core Design

Real-world network intrusion detection faces three simultaneous constraints: **extreme class imbalance** (rare attacks buried in benign traffic), **strict edge/memory budgets** on embedded gateways, and **zero-leakage chronological deployment** where random flow shuffling is invalid.

AnchorIDS addresses these with four lightweight mechanisms:
1. **Degree-Scaled Spatial GAT (`h=22, head_dim=12`):** Captures local host-interaction structure in a single message-passing layer without deep over-smoothing.
2. **Asymmetric Flow-Degree Pooling (`62 -> 22`):** Concatenates endpoint embeddings (`h_u, h_v`), `15-D` transport features, and `3-D` directed degree asymmetry (`log1p(deg_out)`, `log1p(deg_in)`, `deg_diff`) to distinguish scanners, DDoS sources, and normal clients.
3. **Compact Multi-Scale Flow Conditioning (`CompactMFC_FiLM`) + Causal GRU (`d_h=6`):** Modulates flow representations using snapshot context (`[g_mean, g_attn]`) across consecutive 10-second windows.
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

## 4. Benchmark Results (5 Datasets × 3 Seeds: `42, 1024, 2025`)

All 9 models are trained under the identical Continuous Power-Law Focal Loss ($\gamma=1.5, \alpha=0.35$), `AdamW`, and cosine annealing protocol.

### 4.1 Parameter Efficiency & Overall Ranking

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

| Dataset | Macro-F1 | Flow Acc | FAR (FPR) | ROC-AUC | PR-AUC | Binary Prec | Binary Rec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Edge-IIoTset` | 74.74% | 97.82% | 2.12% | 99.99% | 100.00% | 99.48% | 99.93% |
| `NF-UNSW-NB15` | 44.53% | 96.59% | 0.07% | 100.00% | 99.97% | 99.27% | 99.72% |
| `NF-BoT-IoT` | 83.79% | 97.61% | 28.92% | 99.05% | 99.99% | 99.74% | 98.52% |
| `NF-CSE-CIC-IDS2018` | 78.78% | 99.26% | 0.10% | 99.02% | 97.86% | 99.26% | 94.82% |
| `NF-ToN-IoT` | 83.63% | 93.20% | 8.86% | 98.91% | 98.60% | 89.08% | 96.37% |
| **5-Dataset Mean** | **73.09%** | **96.90%** | **8.01%** | **99.39%** | **99.28%** | **97.37%** | **97.87%** |

Full per-seed JSON logs (including per-class F1 scores) are stored in [results/anchorids_3seed_results.json](results/anchorids_3seed_results.json) and [results/baselines_3seed_results.json](results/baselines_3seed_results.json).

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

**Measured Throughput (`scripts/benchmark_inference.py`):**
- **CPU:** `0.4888 µs/flow` (`2.046 M flows/s`, `18.76 KB` FP32 weights)
- **CUDA (RTX 3080 Ti):** `0.399 µs/flow` (`2.506 M flows/s`, `28.58 MB` peak VRAM)

---

## 6. Scope, Limitations & License

- **Unified Baseline Protocol:** All 7 flow-level baselines (`edge_mlp.py`, `edge_gatv2.py`, `e_graphsage.py`, `e_graphsage_pp.py`, `e_resgat.py`, `fecograph.py`, `threed_ids.py`) in `models/baselines/` use the audited per-paper architectures trained under the identical supervised 10s-snapshot focal-loss loop (`ContinuousPowerLawFocalLoss`, `AdamW`, `50/80` epochs, Seed-42 `val`-selected `lr`) to isolate architectural differences from loss/split differences. *`TGN-IDS` (`tgn_ids.py`) is preserved from our 10s flow-level temporal adaptation under the same loss/split protocol, as the original TGN-IDS formulation targets graph/snapshot-level lateral movement detection rather than per-flow classification.
- **Windowing Latency:** 10-second snapshot grouping enables `0.399 µs/flow` batched GPU inference, at the cost of up to 10s window-closure latency.
- **Benign-Minority Variance:** On `NF-BoT-IoT` (`~1.8%` benign flows), 3-seed FAR averages `28.92%` (`41.25%`, `9.10%`, `36.39%`).
- **Offline Evaluation:** Benchmarks use static chronological splits rather than live streaming packet capture.
- **License:** MIT — see [LICENSE](LICENSE).
