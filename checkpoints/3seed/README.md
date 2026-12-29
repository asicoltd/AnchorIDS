# Verified Protocol 1 Checkpoints (`float32` Train-Only Z-Score)

These 15 checkpoints (`anchorids_<dataset>_seed{42,1024,2025}.pt`) replace the previous mismatched `0ac0198` weights (preserved in git history at commit `29ad7d1` and archived in `repro_artifacts/protocol1_0ac0198_15ckpts/`). Root `checkpoints/anchorids_<dataset>.pt` mirror the verified `seed42` weights so all 20 `.pt` files in `checkpoints/` load cleanly with `strict=True` against `models/anchorids.py`.

## Training & Evaluation Configuration
- **Recurrence:** Batched `nn.GRUCell(44, 6)` with mean-expand carry-over across batches.
- **Edge features 8–9:** `precompute_edge_descriptors(..., f89_mode="ttl")` (`(clamp(f, 0)/255).clamp(max=1.0)`, preserving `max() <= 1.0` passthrough on pre-normalized ports in `NF-UNSW-NB15`).
- **Standardization:** Every checkpoint embeds its verified train-only `float32` Z-score dictionary under `ckpt["norm_stats"]` (`x_mean`, `x_std`, `ea_mean`, `ea_std`, `sd_mean`, `sd_std`, clamped to `[-10, 10]`, with `static_desc[:, 6] = log1p(clamp(..., 0))`). Note: `scripts/eval_cross_dataset.py` and `scripts/eval_xai_faithfulness.py` load these weights via `engine/data_loader.py` (unstandardized); apply `ckpt["norm_stats"]` when reproducing exact test scores.
- **`bidir_gat`:** `True` for `Edge-IIoTset`, `NF-UNSW-NB15`, `NF-BoT-IoT` (`max_edges <= 32000`); `False` for `NF-CSE-CIC-IDS2018`, `NF-ToN-IoT`.
- **`benign_bias`:** `0.0` (unbiased; no validation FAR bias calibration).
- **Environment:** Python `3.11.9`, PyTorch `2.13.0+cu126`, CUDA `12.6`, PyG `2.8.0.post1`, `NVIDIA GeForce RTX 3080 Ti (12GB)`.

## Reproduced vs. Archived Protocol 1 Results
| Dataset | Replaced Weights (F1 / Acc / FAR) | Archived `anchorids_3seed_results.json` |
|---|---|---|
| `Edge-IIoTset` | `74.80% / 97.82% / 2.12%` | `74.74% / 97.82% / 2.12%` |
| `NF-UNSW-NB15` | `44.66% / 96.62% / 0.06%` | `44.53% / 96.59% / 0.07%` |
| `NF-BoT-IoT` | `84.63% / 98.12% / 29.14%` | `83.79% / 97.61% / 28.92%` |
| `NF-CSE-CIC-IDS2018` | `78.78% / 99.26% / 0.10%` | `78.78% / 99.26% / 0.10%` |
| `NF-ToN-IoT` | `83.63% / 93.20% / 8.86%` | `83.63% / 93.20% / 8.86%` |
| **5-DS Macro Mean** | **`73.30% / 97.00% / 8.05%`** | **`73.09% / 96.90% / 8.01%`** |

Full per-checkpoint metadata, SHA-256 digests, class orderings, test flow counts, and `C × C` confusion matrices are stored in [`task16_7309_repro_manifest.json`](task16_7309_repro_manifest.json).
