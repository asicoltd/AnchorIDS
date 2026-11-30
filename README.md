# AnchorIDS

Code and evaluation logs for **AnchorIDS**, a strict `< 5,000`-parameter spatio-temporal graph intrusion detection model combining degree-scaled Graph Attention (`h=22, head_dim=12`), asymmetric flow-degree augmentation, Compact Multi-Scale Flow Conditioning (`CompactMFC_FiLM`), a causal `[g_mean, g_attn]` macro-snapshot GRU temporal adapter (`d_h=6`), and a 3-prototype Benign hyperspherical cosine head (`K_b=3`, `4,693–4,913` parameters across `C ∈ {5, 10, 13, 15}`), alongside 9 reference IDS baseline implementations.

## Setup

```bash
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.5.1, PyTorch Geometric 2.6.1, and CUDA 12.4 on an NVIDIA GeForce RTX 3080 Ti (12 GB), as well as Raspberry Pi 4B (4 GB) and Raspberry Pi Zero 2 W (512 MB).

## Datasets

Raw datasets are not included due to size. See [DATASET.md](DATASET.md) for download sources and preprocessing steps.

```bash
python scripts/build_clean_inductive.py --dataset NF-UNSW-NB15
```

## Unit Tests & Training

Verify architecture and loss unit tests (`4,693–4,913` parameters across `C ∈ {5, 10, 13, 15}`):

```bash
python scripts/test_anchorids_unit.py
python scripts/test_loss_unit.py
```

Train AnchorIDS on a benchmark dataset:

```bash
python scripts/train_anchorids.py --dataset NF-UNSW-NB15 --epochs 50 --patience 10
```

## Benchmark Results (5 Datasets × 3 Seeds: `42, 1024, 2025`)

All models are trained under the same Continuous Power-Law Focal Loss ($\gamma=1.5, \alpha=0.35$), AdamW, and cosine annealing across 3 seeds (`42, 1024, 2025`) on `Edge-IIoTset`, `NF-UNSW-NB15`, `NF-BoT-IoT`, `NF-CSE-CIC-IDS2018`, and `NF-ToN-IoT`.

| Model | Params (`C=5..15`) | `Edge-IIoTset` | `NF-UNSW-NB15` | `NF-BoT-IoT` | `NF-CSE-CIC-IDS2018` | `NF-ToN-IoT` | **5-DS Macro F1** | **Acc** | **FAR** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AnchorIDS** | **4,693–4,913** | **74.74%** | 44.53% | 83.79% | **78.78%** | **83.63%** | **73.09%** | **96.90%** | 8.01% |
| 3D-IDS | 20,405–20,895 | 72.02% | **46.74%** | 82.38% | 78.41% | 80.22% | 71.95% | 96.49% | 10.86% |
| Edge-MLP | 21,765–23,055 | 71.62% | 46.05% | 75.39% | 78.53% | 78.68% | 70.05% | 96.24% | 7.59% |
| TGN-IDS | 30,149–30,639 | 69.94% | 45.31% | 78.41% | 73.51% | 77.78% | 68.99% | 96.17% | 11.84% |
| Edge-GATv2 | 21,573–22,223 | 69.97% | 44.65% | 69.85% | 75.09% | 77.10% | 67.33% | 94.00% | **6.52%** |
| E-GraphSAGE+CausalGRU | 29,542–30,112 | 67.35% | 33.16% | **83.95%** | 71.83% | 79.86% | 67.23% | 95.42% | 8.72% |
| E-ResGAT | 14,741–15,231 | 71.63% | 43.82% | 66.30% | 72.68% | 79.99% | 66.88% | 92.52% | 11.46% |
| E-GraphSAGE | 28,037–28,687 | 70.22% | 38.35% | 73.62% | 72.63% | 75.78% | 66.12% | 95.29% | 16.42% |
| E-GraphSAGE++ | 45,653–46,143 | 68.35% | 37.68% | 81.49% | 53.59% | 72.92% | 62.81% | 95.90% | 14.86% |
| FeCoGraph | 15,701–16,191 | 41.44% | 42.87% | 40.59% | 70.77% | 49.07% | 48.95% | 76.63% | 12.60% |

Full per-seed JSON logs are in [results/anchorids_3seed_results.json](results/anchorids_3seed_results.json) and [results/baselines_3seed_results.json](results/baselines_3seed_results.json).
