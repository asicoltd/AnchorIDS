# Quickstart, Reproducibility & Measured Throughput

← [Back to README](../README.md) · [Dataset & Split Details](../DATASET.md)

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

## Measured Throughput & Memory (`scripts/benchmark_inference.py`, `C=10`, `18.76 KB` FP32 / `9.38 KB` FP16 / `4.69 KB` INT8)
- **CPU (Desktop):** `0.5828 µs/flow` (`1.716 M flows/s`) model-only | `0.1223 µs/flow` prep | `0.7052 µs/flow` (`1.418 M flows/s`) end-to-end
- **CUDA (RTX 3080 Ti):** `0.478 µs/flow` (`2.092 M flows/s`) model-only | `0.1462 µs/flow` prep | `0.6243 µs/flow` (`1.602 M flows/s`) end-to-end | `29.5 MB` peak VRAM
- **Edge CPU (Raspberry Pi 4 Model B, 4GB `aarch64`):** `9.8278 µs/flow` (`0.102 M flows/s`) model-only
- **Raw CSV-to-Graph Construction (`scripts/build_clean_inductive.py`, `NF-UNSW-NB15-v3.csv`, `2,365,424` flows → `2,361,728` split edges across `8,585` 10s graphs):** Polars CSV load `6.64s` | Chronological 10s PyG graph building `6.06s` (`~390 K flows/s`, `2.57 µs/flow`) | Full end-to-end (`CSV read + graph build + train-only Z-score + pickle write`) `16.61s` (`142.2 K flows/s`, `7.03 µs/flow`).
