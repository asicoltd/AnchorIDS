# Protocol 2: Uncapped Walk-Forward Prequential (259 1-Hour Blocks, 14.78M Test Flows)

← [Back to README](../README.md) · [Dataset & Split Details](../DATASET.md)

To evaluate streaming deployment without the 25K-edge burst cap (`E_max = uncapped`), all 8 flow-level neural models are evaluated chronologically block-by-block across **259 1-hour blocks** (`29m Train | 1m Purge | 14m Val | 1m Purge | 15m Test`, built by [scripts/build_uncapped_graphs.py](../scripts/build_uncapped_graphs.py)) with causal per-block Z-score normalization and bounded attack replay ([scripts/walk_forward_eval.py](../scripts/walk_forward_eval.py) `--mode continual --lg_chunk_size 1000`). Within block $b$, `b_va` and `b_te` are excluded from `(\mu_b, \sigma_b)` and `replay_by_cls`, and `b_te` is evaluated **pre-update**; after block $b$ finishes, `b_tr + b_va + b_te` are appended to both `past_all_graphs` and `replay_by_cls` for subsequent blocks $b+1 \ldots N$.

![Uncapped Walk-Forward Mean Pooled Macro-F1](../assets/chart_wf_pooled_macro_f1.png)

![Uncapped Walk-Forward Mean Pooled Accuracy](../assets/chart_wf_pooled_accuracy.png)

![Uncapped Walk-Forward Mean Pooled FAR](../assets/chart_wf_pooled_far.png)

![Uncapped Walk-Forward Per-Dataset Macro-F1](../assets/chart_wf_per_dataset_f1.png)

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

Full per-dataset and per-block logs: [results/uncapped_walk_forward_results.json](../results/uncapped_walk_forward_results.json).
