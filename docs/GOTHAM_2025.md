# Independent 6th External Dataset: GothamDataset2025 (2025 IoT Botnet Corpus)

← [Back to README](../README.md) · [Full Split & Class Counts](../DATASET.md#gothamdataset2025-external-zero-day-corpus-scriptsbuild_gotham_samplepy-scriptseval_gotham_2025py)

![GothamDataset2025 External Zero-Day Validation](../assets/chart_gotham_zeroday.png)

Evaluated on 8 packet-capture CSVs (`13,104,317` packets → `8,891,905` 10s aggregated flows, `17` classes) built via [scripts/build_gotham_sample.py](../scripts/build_gotham_sample.py) and tested via [scripts/eval_gotham_2025.py](../scripts/eval_gotham_2025.py) (`epochs=30`, `seed=42`, `lr=2.5e-3`, `wd=5e-5`, `CosineAnnealingLR`, focal $\gamma=1.5, \alpha=0.35$).

## Why Closed-Set Accuracy Is `0.04%` (Unseen Zero-Day `Mirai` Burst)
- **Train (`1,204` graphs, `96,520` flows, `12.25%` Benign):** Contains `Merlin` botnet, `TCP/UDP Scan`, and `Telnet Brute Force` — **`0` Mirai flows**.
- **Test (`316` graphs, `7,513,851` flows, `0.041%` Benign):** **`99.96%` (`7,510,768` flows) belong to 4 unseen `Mirai` botnet families** (`Mirai GRE/TCP/UDP Flooding`, `Mirai C&C Communication`) absent from `train`.
- Consequently, any closed-set 17-class classifier can at most match the `3,083` `Benign` flows (`3,083 / 7,513,851 = 0.041%`), making **zero-day binary anomaly detection (`1 - P(Benign)`)** the decisive metric.

| Model | Params | 17-Class Acc | Macro-F1 | FAR | **Zero-Day Binary ROC-AUC** |
|---|---:|---:|---:|---:|---:|
| **AnchorIDS** | **4,957** | 0.04% | **8.26%** | 0.49% | **100.00%** |
| Edge-MLP | 11,793 | 0.04% | 0.02% | 0.71% | 76.39% |
| E-GraphSAGE | 26,769 | 0.04% | 0.01% | **0.32%** | 18.88% |
