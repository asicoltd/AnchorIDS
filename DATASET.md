# Datasets and Preprocessing

## Corpora Summary

| Dataset | Snapshots (10s) | Nodes | Total Edges | Test Edges | Classes |
|---|---:|---:|---:|---:|---:|
| Edge-IIoTset | 4,678 | 18 | 40,075 | 7,879 | 13 |
| NF-UNSW-NB15 | 8,585 | 45 | 2,361,728 | 509,289 | 10 |
| NF-BoT-IoT | 7,461 | 27 | 5,457,293 | 836,784 | 5 |
| NF-ToN-IoT | 32,898 | 36 | 23,623,388 | 3,841,810 | 10 |
| NF-CSE-CIC-IDS2018 | 36,592 | 512 | 19,533,621 | 3,355,493 | 15 |
| **Total** | **90,214** | **638** | **51,016,105** | **8,551,255** | **15 max** |

## Raw Data Sources

* **NetFlow-v3 datasets** (`NF-UNSW-NB15`, `NF-BoT-IoT`, `NF-ToN-IoT`, `NF-CSE-CIC-IDS2018`): available from the [UQ NIDS Datasets](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) (Sarhan *et al.*).
* **Edge-IIoTset** (`DNN-EdgeIIoT-dataset.csv`): available on IEEE DataPort and Kaggle (Ferrag *et al.*).

## Graph Construction (`scripts/build_clean_inductive.py`)

* **Directed multigraphs:** Each flow is kept as an individual directed edge (`src_ip -> dst_ip`) with 15-D transport features. Active IPs inside each window are indexed locally (`0..N-1`) with 8-D node summary features and no node truncation.
* **10-second windows and burst cap:** Flows are grouped into 10-second windows (`FLOW_START_MILLISECONDS // 10000 * 10`). Windows exceeding 25,000 edges are sampled down to 25,000 (`seed=42`) to fit all baseline models in GPU memory.
* **Chronological splits:** Data is split 60% train, 20% validation, and 20% test in chronological order without random flow shuffling. `NF-UNSW-NB15` includes 60-second purge buffers between splits. For multi-phase corpora (`NF-BoT-IoT`, `NF-ToN-IoT`, `NF-CSE-CIC-IDS2018`), splits are taken chronologically within campaigns so all classes appear in train, validation, and test.
* **Normalization:** Feature means and standard deviations (`norm_stats.json`) are computed on the training split only.

## Uncapped 10s Walk-Forward Protocol (`scripts/walk_forward_eval.py`)

To evaluate streaming deployment without burst sampling or static split assumptions, we additionally provide an **Uncapped 10s Walk-Forward (Prequential)** benchmark across all 5 datasets:

| Dataset | 1-Hour Blocks | Pooled Test Flows | Classes (`C`) |
|---|---:|---:|---:|
| `Edge-IIoTset` | 13 | 3,627 | 13 |
| `NF-UNSW-NB15` | 25 | 588,916 | 10 |
| `NF-BoT-IoT` | 22 | 3,404,154 | 5 |
| `NF-CSE-CIC-IDS2018` | 103 | 4,791,199 | 15 |
| `NF-ToN-IoT` | 96 | 5,988,001 | 10 |
| **Total** | **259** | **14,775,897** | **15 max** |

* **Uncapped 10s Snapshots:** The 25,000-edge burst cap is removed so 100% of flows in every 10-second window are retained. For line-graph baselines (`E-ResGAT`, `FeCoGraph`), `scripts/walk_forward_eval.py` applies deterministic vectorized `fast_line_graph` mini-batch chunking (`--lg_chunk_size 1000`) with gradient accumulation so all flows are evaluated without OOM.
* **1-Hour Chronological Blocks (`29m Train | 1m Purge | 14m Val | 1m Purge | 15m Test`):** Snapshots are partitioned by `floor(window_start_unix / 3600)` into non-overlapping 1-hour blocks with strict 1-minute purge gaps separating Train, Validation, and Test windows. Only complete blocks containing all three splits are evaluated.
* **Zero-Leakage Per-Block Normalization:** At block $b$, feature Z-score statistics ($\mu, \sigma$) are fit strictly on past observed history ($B_{1..b-1}$) plus $B_b(\text{Train})$—never touching Validation or Test flows.
* **Continual Replay (`--mode continual`):** Each model walks forward sequentially across blocks, fine-tuning on $B_b(\text{Train})$ combined with a bounded attack replay buffer (`--replay_per_class 8` snapshots per seen attack class) under `ContinuousPowerLawFocalLoss` ($\gamma=1.5, \alpha=0.35$).

## Preprocessed Split Checksums (SHA-256 Prefix)

| Dataset | `train_graphs.pkl` | `val_graphs.pkl` | `test_graphs.pkl` |
|---|---|---|---|
| `Edge-IIoTset` | `094af1cc005a8cf1` | `28b873e9119e3581` | `22aa6947d53fe331` |
| `NF-UNSW-NB15` | `b32b79f2bec62e76` | `aa87fb3e49c5309c` | `0714860c033c5366` |
| `NF-BoT-IoT` | `7325997c1b839c1e` | `d0d3e4b870f5d397` | `14dafbe234273191` |
| `NF-ToN-IoT` | `8a15e2346ae27a98` | `a3c0358224c12b83` | `a73e20c38b3e9110` |
| `NF-CSE-CIC-IDS2018` | `0a3aa9ca9ea59e12` | `f222a884be415afb` | `c505ef5287b89913` |
