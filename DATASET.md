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
* **Normalization & Feature Schema:** Train-only feature means and standard deviations (`norm_stats.json`) are saved during preprocessing, **but `engine/data_loader.py` does not load `norm_stats.json`**. Instead, `models/anchorids.py` (`precompute_edge_descriptors`) transforms raw edge features via `log1p(clamp(raw_edge_attr, min=0.0))` (cast to `bfloat16`) and passes raw node features `g.x` for all Protocol 1 neural and classical runs. (On `GothamDataset2025`, `build_gotham_sample.py` applies train-only Z-score normalization to `g.x` when writing pickles, while `edge_attr` remains raw and `eval_gotham_2025.py` applies `log1p`.) Note also that four archived Protocol 1 splits (`EdgeIIoTset_v13_10m`, `NFBoTIoT_v13_10m`, `NFToNIoT_v13_10m`, `NFCSE_CICIDS2018_v13_10m`) store `min_ttl`/`max_ttl` at edge indices 8–9, whereas `NFUNSW_NB15_clean_10s` and all five Protocol 2 `*_uncapped_10s` splits store `src_port`/`dst_port`. `build_clean_inductive.py` reproduces the `*_clean_10s` port schema.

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

* **Uncapped 10s Snapshots (`scripts/build_uncapped_graphs.py`):** The 25,000-edge burst cap is removed so 100% of flows in every 10-second window are retained. For line-graph baselines (`E-ResGAT`, `FeCoGraph`), `scripts/walk_forward_eval.py` applies deterministic vectorized `fast_line_graph` mini-batch chunking (`--lg_chunk_size 1000`) with gradient accumulation so all flows are evaluated without OOM.
* **1-Hour Chronological Blocks (`29m Train | 1m Purge | 14m Val | 1m Purge | 15m Test`):** Snapshots are partitioned into active 1-hour blocks of 360 ten-second windows (`174` train / `6` purge / `84` val / `6` purge / `90` test) with strict 1-minute purge gaps separating Train, Validation, and Test windows. Only complete blocks containing all three splits are evaluated.
* **Causal Per-Block Normalization:** At block $b$, feature Z-score statistics ($\mu_b, \sigma_b$) are fit strictly on past completed blocks ($B_{1..b-1}$) plus $B_b(\text{Train})$ — never touching $B_b(\text{Val})$ or $B_b(\text{Test})$ before scoring.
* **Continual Replay (`--mode continual`):** Each model walks forward sequentially across blocks, fine-tuning on $B_b(\text{Train})$ combined with a bounded attack replay buffer (`--replay_per_class 8` snapshots per seen attack class) under `ContinuousPowerLawFocalLoss` ($\gamma=1.5, \alpha=0.35$). After block $b$ finishes (and strictly post-evaluation), $B_b(\text{Train}) \cup B_b(\text{Val}) \cup B_b(\text{Test})$ are appended to both `past_all_graphs` (cumulative Z-score history) and `replay_by_cls` for subsequent blocks $b+1 \ldots N$ (in both `walk_forward_eval.py` lines 810–817 and `walk_forward_classical.py` lines 219–228).

## Preprocessed Split Checksums (SHA-256 Prefix)

| Dataset | `train_graphs.pkl` | `val_graphs.pkl` | `test_graphs.pkl` |
|---|---|---|---|
| `Edge-IIoTset` | `094af1cc005a8cf1` | `28b873e9119e3581` | `22aa6947d53fe331` |
| `NF-UNSW-NB15` | `b32b79f2bec62e76` | `aa87fb3e49c5309c` | `0714860c033c5366` |
| `NF-BoT-IoT` | `7325997c1b839c1e` | `d0d3e4b870f5d397` | `14dafbe234273191` |
| `NF-ToN-IoT` | `8a15e2346ae27a98` | `a3c0358224c12b83` | `a73e20c38b3e9110` |
| `NF-CSE-CIC-IDS2018` | `0a3aa9ca9ea59e12` | `f222a884be415afb` | `c505ef5287b89913` |

## GothamDataset2025 External Zero-Day Corpus (`scripts/build_gotham_sample.py`, `scripts/eval_gotham_2025.py`)

* **Source & Flow Aggregation:** First 8 processed packet-capture CSVs (`13,104,317` packets → `8,891,905` 10s flows across `17` classes; `Unknown` labels dropped) aggregated into the `15-D` `EDGE_COLS` schema.
* **Label Mapping (`class_names.json`):** `Benign` is assigned index `0`, with the remaining 16 attack labels sorted alphabetically (`['Benign', 'C&C Communication', 'CoAP Amplification', 'File Download', 'Ingress Tool Transfer', 'Merlin C&C Communication', 'Merlin ICMP Flooding', 'Merlin TCP Flooding', 'Merlin UDP Flooding', 'Mirai C&C Communication', 'Mirai GRE Flooding', 'Mirai TCP Flooding', 'Mirai UDP Flooding', 'Reporting', 'TCP Scan', 'Telnet Brute Force', 'UDP Scan']`).
* **Per-CSV Chronological Split & Benign Prevalence:** Within each CSV, 10s windows are split chronologically (`60% Train | 60s (6-window) Purge | 20% Val | 60s Purge | 20% Test`), with `train` capped at `25,000` flows/window:
  * **Train (`1,204` graphs, `96,520` flows):** `Benign = 11,826` (`12.25%`), `Merlin TCP Flooding = 60,000`, `Merlin UDP Flooding = 15,000`, `UDP Scan = 4,201`, `Telnet Brute Force = 2,624`, `TCP Scan = 2,540`, `Merlin C&C = 282`, `Merlin ICMP Flooding = 39`, `Ingress Tool Transfer = 6`, `CoAP Amplification = 2` (**`0` Mirai flows**).
  * **Val (`399` graphs, `1,086,599` flows)** and **Test (`316` graphs, `7,513,851` flows):** `Benign = 3,083` (`0.041%`), `Mirai GRE Flooding = 3,011,620`, `Mirai TCP Flooding = 2,953,369`, `Mirai UDP Flooding = 1,545,627`, `Mirai C&C Communication = 152` (**`99.96%` unseen Mirai**; `~195K` flows sit in purge buffers or above the 25K train cap).
* **Why Closed-Set Accuracy Is `0.04%` (Not a Mapping Bug):** Because `99.96%` (`7,510,768 / 7,513,851`) of test flows belong to 4 `Mirai` classes absent from `train`, any closed-set 17-class classifier can at most match the `3,083` `Benign` flows (`3,083 / 7,513,851 = 0.041%`). Binary anomaly detection (`1 - P(Benign)`) directly measures zero-day separation (`AnchorIDS`: `100.00%` ROC-AUC, `0.49%` FAR).
* **Baseline Hyperparameters (`scripts/eval_gotham_2025.py`):** `AnchorIDS`, `Edge-MLP`, and `E-GraphSAGE` are all trained identically (`epochs=30`, `seed=42`, `ContinuousPowerLawFocalLoss(alpha=0.35, gamma=1.5)`, `AdamW(lr=2.5e-3, wd=5e-5)`, `CosineAnnealingLR(T_max=50, eta_min=1e-4)`, `bfloat16` autocast, `val` Macro-F1 checkpointing; no per-model hyperparameter sweep).
