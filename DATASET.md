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
