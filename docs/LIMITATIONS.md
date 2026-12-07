# Scope, Limitations & License

← [Back to README](../README.md)

- **Unified Baseline Protocol & Input Parity:** All 7 flow-level baselines ([edge_mlp.py](../models/baselines/edge_mlp.py), [edge_gatv2.py](../models/baselines/edge_gatv2.py), [e_graphsage.py](../models/baselines/e_graphsage.py), [e_graphsage_pp.py](../models/baselines/e_graphsage_pp.py), [e_resgat.py](../models/baselines/e_resgat.py), [fecograph.py](../models/baselines/fecograph.py), [threed_ids.py](../models/baselines/threed_ids.py)) use the audited per-paper architectures trained under the identical supervised 10s-snapshot focal-loss loop (`ContinuousPowerLawFocalLoss`, `AdamW`, `50/80` epochs, Seed-42 `val`-selected `lr`) on the same `15-D` `EDGE_COLS` + `8-D` `NODE_COLS` inputs (while `AnchorIDS` additionally derives `static_desc`, `proto_idx`, and `3-D deg_asym`). `TGN-IDS` ([tgn_ids.py](../models/baselines/tgn_ids.py)) is preserved from our 10s flow-level temporal adaptation under the same loss/split protocol, as the original TGN-IDS formulation targets graph/snapshot-level lateral movement detection rather than per-flow classification.
- **Windowing Latency:** 10-second snapshot grouping enables `0.399 µs/flow` batched GPU inference, at the cost of up to 10s window-closure latency.
- **Benign-Minority Variance:** On `NF-BoT-IoT` (`~1.8%` benign flows), 3-seed FAR averages `28.92%` (`41.25%`, `9.10%`, `36.39%`).
- **Offline Evaluation:** Benchmarks use static chronological splits rather than live streaming packet capture.
- **NetFlow-Limited / Unobservable Attack Classes (Cross-Model Proof):** Because NetFlow exposes only `15-D` L3/L4 header statistics (never L7 HTTP/SQL payloads), **all 9 models** (`AnchorIDS` and all 8 `13K–81K` baselines) fail on the same payload-dependent or ultra-rare classes (`3-Seed Mean F1`):
  - `NF-UNSW-NB15`: `Worms` (`AnchorIDS 0.0%` vs. `Best Baseline 3.4%`), `DoS` (`0.4%` vs. `1.3%`), `Backdoor` (`2.1%` vs. `4.1%`)
  - `NF-CSE-CIC-IDS2018`: `Brute_Force_-Web` (`9.8%` vs. `11.9%`), `SQL_Injection` (`10.9%` vs. `16.5%`), `Infilteration` (`28.7%` vs. `28.9%`)
  - `Edge-IIoTset`: `Uploading` (`11.8%` vs. `14.5%`)
- **License:** MIT — see [LICENSE](../LICENSE).
