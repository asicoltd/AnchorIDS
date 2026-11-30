# AnchorIDS

Code and evaluation logs for **AnchorIDS**, a strict `< 5,000`-parameter spatio-temporal graph intrusion detection model combining degree-scaled Graph Attention (`h=22, head_dim=12`), asymmetric flow-degree augmentation, Compact Multi-Scale Flow Conditioning (`CompactMFC_FiLM`), a causal `[g_mean, g_attn]` macro-snapshot GRU temporal adapter (`d_h=6`), and a 3-prototype Benign hyperspherical cosine head (`K_b=3`, `4,693–4,913` parameters across `C ∈ {5, 10, 13, 15}`), alongside 8 reference IDS baseline implementations.

## Architecture

![AnchorIDS Architecture](assets/anchorids_architecture.png)

### Parameter Breakdown

| Module | Configuration | `C = 5` (`NF-BoT-IoT`) | `C = 10` (`UNSW`, `ToN`) | `C = 13` (`Edge-IIoT`) | `C = 15` (`CIC-IDS2018`) |
|---|---|---:|---:|---:|---:|
| `spatial_encoder` | 1L, 1H, `head_dim=12`, `h=22` | 846 | 846 | 846 | 846 |
| `flow_pooling` | `cat[h_u, h_v, e_15, deg_3]` (`62 -> 22`) | 1,914 | 1,914 | 1,914 | 1,914 |
| `mfc_film` | `CompactMFC_FiLM` (`film_h=8`, `proto_dim=4`) | 665 | 665 | 665 | 665 |
| `temporal_adapter` | `GRUCell(44, 6)` + `Linear(6, 22)` + gate | 1,091 | 1,091 | 1,091 | 1,091 |
| `temp_attn` | `Linear(22, 1)` snapshot attention | 22 | 22 | 22 | 22 |
| `classifier` | `HingeMultiProtoBenignHead` (`K_b=3`, learnable `τ`) | 155 | 265 | 331 | 375 |
| **Total Trainable Params** | **Strict `< 5,000` budget** | **4,693** | **4,803** | **4,869** | **4,913** |

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.5.1, PyTorch Geometric 2.6.1, and CUDA 12.4 on an NVIDIA GeForce RTX 3080 Ti (12 GB).

## Datasets

Raw datasets are not included due to size. See [DATASET.md](DATASET.md) for download sources and preprocessing steps.

| Dataset | Snapshots (10s) | Nodes | Total Edges | Test Edges | Classes (`C`) |
|---|---:|---:|---:|---:|---:|
| `Edge-IIoTset` | 4,678 | 18 | 40,075 | 7,879 | 13 |
| `NF-UNSW-NB15` | 8,585 | 45 | 2,361,728 | 509,289 | 10 |
| `NF-BoT-IoT` | 7,461 | 27 | 5,457,293 | 836,784 | 5 |
| `NF-ToN-IoT` | 32,898 | 36 | 23,623,388 | 3,841,810 | 10 |
| `NF-CSE-CIC-IDS2018` | 36,592 | 512 | 19,533,621 | 3,355,493 | 15 |
| **Total** | **90,214** | **638** | **51,016,105** | **8,551,255** | **15 max** |

- **Directed multigraphs:** Flows are preserved as individual directed edges (`15-D` transport features) with `8-D` node summary features and `3-D` degree asymmetry (`log1p(deg_out)`, `log1p(deg_in)`, `deg_diff`).
- **10-second windows & burst cap:** Flows are grouped into 10-second windows (`E_max <= 25,000` edges per snapshot).
- **Chronological splits:** 60% train / 20% validation / 20% test in chronological order without random flow shuffling, with training-only z-score normalization (`norm_stats.json`).

```bash
python scripts/build_clean_inductive.py --dataset NF-UNSW-NB15
```

## Unit Tests, Training, and Inference Benchmark

Verify architecture and loss unit tests (`4,693–4,913` parameters across `C ∈ {5, 10, 13, 15}`):

```bash
python scripts/test_anchorids_unit.py
python scripts/test_loss_unit.py
```

Train AnchorIDS on a benchmark dataset:

```bash
python scripts/train_anchorids.py --dataset NF-UNSW-NB15 --epochs 50 --patience 10
```

Profile batched inference latency and throughput (`C=10`, `32 × 500 = 16,000` flows/step):

```bash
python scripts/benchmark_inference.py
```

- **CPU:** `0.4888 µs/flow` (`2.046 M flows/s`, `18.76 KB` FP32 weights)
- **CUDA (RTX 3080 Ti):** `0.399 µs/flow` (`2.506 M flows/s`, `28.58 MB` peak VRAM)

## Benchmark Results (5 Datasets × 3 Seeds: `42, 1024, 2025`)

All models are trained under the same Continuous Power-Law Focal Loss ($\gamma=1.5, \alpha=0.35$), AdamW, and cosine annealing across 3 seeds (`42, 1024, 2025`) on `Edge-IIoTset`, `NF-UNSW-NB15`, `NF-BoT-IoT`, `NF-CSE-CIC-IDS2018`, and `NF-ToN-IoT`.

![Parameter Efficiency & Overall Ranking](assets/benchmark_pareto.png)

![Multi-Metric Benchmark Across All 9 Models](assets/benchmark_metrics_comparison.png)

![Per-Dataset Macro-F1 Comparison](assets/benchmark_per_dataset.png)

### Comparative Macro-F1 Across 8 Reference Baselines

| Model | Params (`C=5..15`) | `Edge-IIoTset` | `NF-UNSW-NB15` | `NF-BoT-IoT` | `NF-CSE-CIC-IDS2018` | `NF-ToN-IoT` | **5-DS Macro F1** | **Acc** | **FAR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** | **4,693–4,913** | **74.74%** | 44.53% | **83.79%** | 78.78% | **83.63%** | **73.09%** | **96.90%** | 8.01% |
| E-ResGAT | 24,485–24,975 | 69.26% | 44.80% | 78.08% | **78.93%** | 79.86% | 70.19% | 96.35% | 8.06% |
| Edge-MLP | 21,765–23,055 | 71.62% | **46.05%** | 75.39% | 78.53% | 78.68% | 70.05% | 96.24% | 7.59% |
| Edge-GATv2 | 21,573–22,223 | 69.97% | 44.65% | 69.85% | 75.09% | 77.10% | 67.33% | 94.00% | **6.52%** |
| E-GraphSAGE | 105,221–106,511 | 72.23% | 38.17% | 69.61% | 70.93% | 80.26% | 66.24% | 95.15% | 10.52% |
| E-GraphSAGE++ | 45,653–46,143 | 68.35% | 37.68% | 81.49% | 53.59% | 72.92% | 62.81% | 95.90% | 14.86% |
| TGN-IDS | 63,398–63,728 | 44.25% | 41.91% | 74.86% | 67.83% | 75.45% | 60.86% | 91.60% | 8.55% |
| 3D-IDS | 25,109–25,599 | 72.10% | 45.70% | 49.16% | 58.65% | 40.86% | 53.29% | 87.18% | 11.46% |
| FeCoGraph | 10,149–10,479 | 48.01% | 40.45% | 38.72% | 68.45% | 52.88% | 49.70% | 75.91% | 14.18% |

### AnchorIDS Operational & Detection Metrics (3-Seed Mean)

![AnchorIDS Operational & Detection Metrics](assets/benchmark_anchorids_operational.png)

| Dataset | Macro-F1 | Flow Acc | FAR (FPR) | ROC-AUC | PR-AUC | Binary Prec | Binary Rec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Edge-IIoTset` | 74.74% | 97.82% | 2.12% | 99.99% | 100.00% | 99.48% | 99.93% |
| `NF-UNSW-NB15` | 44.53% | 96.59% | 0.07% | 100.00% | 99.97% | 99.27% | 99.72% |
| `NF-BoT-IoT` | 83.79% | 97.61% | 28.92% | 99.05% | 99.99% | 99.74% | 98.52% |
| `NF-CSE-CIC-IDS2018` | 78.78% | 99.26% | 0.10% | 99.02% | 97.86% | 99.26% | 94.82% |
| `NF-ToN-IoT` | 83.63% | 93.20% | 8.86% | 98.91% | 98.60% | 89.08% | 96.37% |
| **5-Dataset Mean** | **73.09%** | **96.90%** | **8.01%** | **99.39%** | **99.28%** | **97.37%** | **97.87%** |

Full per-seed JSON logs (including per-class F1 scores) are in [results/anchorids_3seed_results.json](results/anchorids_3seed_results.json) and [results/baselines_3seed_results.json](results/baselines_3seed_results.json).

## Scope & Limitations

- **Baseline scope:** All 8 baselines in `models/baselines/` (`edge_mlp.py`, `edge_gatv2.py`, `e_graphsage.py`, `e_graphsage_pp.py`, `e_resgat.py`, `fecograph.py`, `tgn_ids.py`, `threed_ids.py`) are evaluated under one unified supervised 10s-snapshot focal-loss protocol (`ContinuousPowerLawFocalLoss`, `AdamW`, `50/80` epochs, Seed-42 `val`-selected `lr`) to isolate architectural differences from loss/split differences (`Edge-MLP` and `Edge-GATv2` are generic baselines; `E-GraphSAGE` uses `128-D` hidden layers and `dropout=0.2` with mean-aggregated edge message passing; `E-GraphSAGE++` uses dual node+edge MLP updating; `E-ResGAT` uses `6`-head `ELU` GAT with per-layer node residual concatenation and `edge_res` readout; `FeCoGraph` uses `64 -> 32` edge-augmented `GCNConv` + `ELU` projector and label-aware `SupCon` loss (`tau=0.2`) in a centralized loop without federated `FedAvg` rounds or line-graph conversion; `TGN-IDS` adapts `3`-layer `128 -> 64 -> 32` GraphSAGE + sinusoidal duration encoding + `GRUCell` node memory + temporal attention to `10s` flow-level snapshots; and `3D-IDS` pairs statistical decorrelation + duration-gated disentanglement with `RK2` Perona-Malik diffusion).
- **10-second windowing latency:** Grouping flows into 10-second snapshots enables batched graph inference at `0.399 µs/flow` (CUDA) / `0.4888 µs/flow` (CPU), but introduces up to 10s window-closure latency before classification.
- **Extreme benign-minority variance:** On `NF-BoT-IoT` (`~1.8%` benign flows), 3-seed FAR averages `28.92%` (`41.25%`, `9.10%`, `36.39%`).
- **Offline evaluation:** Benchmarks reflect static chronological splits over pre-built NetFlow/IoT graph datasets (`5` datasets × `3` seeds) rather than live streaming packet capture or continual drift adaptation.

## License

MIT — see [LICENSE](LICENSE).
