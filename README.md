# AnchorIDS: Lightweight, Explainable Graph Intrusion Detection

**`18.76 KB` FP32 · `4,693–4,913` params · beats `13K–81K` GNNs & multi-MB classical GBDTs across `51.0M` NetFlow edges (`p ≤ 0.0026`) + `8.89M` external packet flows**

![AnchorIDS Architecture](assets/anchorids_architecture.png)

## Key Results at a Glance

| Model (Family) | Size / Params | Protocol 1 (5-DS F1) | Protocol 1 Acc / FAR | Protocol 2 (Per-Block F1) |
|---|---|---:|---:|---:|
| **AnchorIDS (Ours)** | **18.8 KB (`4,693–4,913p`)** | **73.09%** | **96.90% / 8.01%** | **69.99%** |
| XGBoost (Classical GBDT) | 6.7 MB | `70.85 ± 0.00%` | 93.42% / 13.92% | `60.57 ± 0.00%` |
| Edge-MLP (Flow Neural) | ~54 KB (`13,061–13,711p`) | 69.18% | 96.26% / 9.60% | `66.15 ± 29.72%` |
| CatBoost (Classical GBDT) | 359.6 MB | `69.00 ± 0.21%` | 93.43% / 14.04% | `58.07 ± 0.38%` |
| DecisionTree (Classical CART) | 1.5 MB | `68.80 ± 0.01%` | 93.17% / 14.00% | `49.78 ± 1.59%` |
| LightGBM (Classical GBDT) | 3.1 MB | `67.83 ± 0.77%` | 93.40% / 13.82% | `52.81 ± 1.43%` |
| E-GraphSAGE++ (GNN) | ~322 KB (`80,325–80,975p`) | 66.35% | 95.69% / 15.17% | `66.61 ± 32.17%` |
| RandomForest (Classical Bagging) | 129.1 MB | `65.13 ± 0.09%` | 91.47% / 5.10% | `48.46 ± 0.17%` |
| E-GraphSAGE (GNN) | ~100 KB (`23,685–26,255p`) | 61.01% | 90.43% / 16.59% | `60.84 ± 32.34%` |
| TGN-IDS* (Temporal GNN) | ~254 KB (`63,398–63,728p`) | 60.86% | 91.60% / 8.55% | — |
| Edge-GATv2 (GNN) | ~58 KB (`14,373–14,703p`) | 60.19% | 91.37% / 15.99% | `58.45 ± 30.37%` |
| E-ResGAT (Line-Graph GNN) | ~18 KB (`4,256–4,896p`) | 53.03% | 88.39% / 19.24% | `50.95 ± 27.11%` |
| 3D-IDS (Temporal GNN) | ~150 KB (`37,384–37,714p`) | 50.97% | 91.62% / 13.11% | `61.10 ± 32.12%` |
| FeCoGraph (Line-Graph GNN) | ~315 KB (`78,565–78,895p`) | 49.02% | 87.46% / 25.66% | `51.16 ± 31.56%` |
| LogisticRegression (Classical Linear) | 0.9 KB | `45.90 ± 1.09%` | 86.73% / 19.91% | `38.85 ± 0.19%` |
| IsolationForest (Unsup., Benign-only) | 16.3 MB | — (`95.08%` Bin-AUC) | — / 10.58% | — |

- **Beats hourly-retrained `XGBoost` in streaming:** Even when `XGBoost` is retrained from scratch on every 1-hour block (`259` blocks × `3` seeds), a single continual `18.8 KB` `AnchorIDS` model leads Per-Block Macro-F1 (**`69.99%` vs. `60.57%`**).
- **Zero-day generalization on unseen `Mirai` (`GothamDataset2025`):** **`100.00%` Binary ROC-AUC** (`0.49%` FAR) across `7.51M` test flows (`99.96%` unseen `Mirai`), while `Edge-MLP` drops to `76.39%` and `E-GraphSAGE` collapses to `18.88%`.
- **Edge-ready throughput:** **`0.102 M flows/s` (`9.83 µs/flow`) on Raspberry Pi 4 (4 GB `aarch64`)**, `1.716 M flows/s` (`0.58 µs/flow`) on Desktop CPU, and `2.092 M flows/s` (`0.48 µs/flow`, `29.5 MB` VRAM) on RTX 3080 Ti.

---

## Documentation Index

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 1-hop GAT, asymmetric degree pooling, FiLM, Causal GRU, parameter budget & built-in XAI |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Protocol 1 (capped 60/20/20, 3 seeds): all 9 neural/GNN models, Wilcoxon tests & per-class highlights |
| [docs/WALK_FORWARD.md](docs/WALK_FORWARD.md) | Protocol 2 (uncapped prequential, 259 1-hour blocks, `14.78M` test flows) across all 8 neural models |
| [docs/ABLATIONS.md](docs/ABLATIONS.md) | Full 5-dataset component-wise ablation (`DegreeScaledGAT`, `FiLM`, `deg_asym`, `Causal GRU`, `kb=3`) |
| [docs/GOTHAM_2025.md](docs/GOTHAM_2025.md) | Independent 6th external dataset (`GothamDataset2025`, `8.89M` flows) zero-day evaluation |
| [docs/CLASSICAL_BASELINES.md](docs/CLASSICAL_BASELINES.md) | 7 classical ML baselines (`XGBoost`, `CatBoost`, `LightGBM`, `RF`, `DT`, `LR`, `IsolationForest`) on P1 & P2 |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | Environment setup, reproduction commands, inference & CSV-to-graph preprocessing benchmarks |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Scope, NetFlow L7 payload blindness proof, benign-minority variance & MIT license |
| [DATASET.md](DATASET.md) | Corpus download links, chronological split rules, `GothamDataset2025` class counts & SHA-256 checksums |

---

## Honest Limitations

1. **L3/L4 NetFlow Payload Blindness:** NetFlow lacks L7 HTTP/SQL payloads, so **all 9 models** fail on payload-dependent classes (`Worms` `0.0%`, `SQL_Injection` `10.9%`, `Uploading` `11.8%`).
2. **10-Second Window Latency:** Snapshot grouping enables sub-microsecond batched inference at the cost of up to `10s` window-closure delay.
3. **Benign-Minority Variance:** On `NF-BoT-IoT` (`~1.8%` benign), 3-seed FAR averages `28.92%`.

---

## 5-Line Quickstart

```bash
pip install -r requirements.txt
python scripts/test_anchorids_unit.py && python scripts/test_loss_unit.py
python scripts/build_clean_inductive.py --dataset NF-UNSW-NB15
python scripts/train_anchorids.py --dataset NF-UNSW-NB15 --epochs 50 --patience 10
python scripts/benchmark_inference.py
```
