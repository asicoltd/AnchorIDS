# AnchorIDS Architecture & Built-in Explainability

← [Back to README](../README.md)

## 1. Motive: Why "Less is More" Matters for IDS

Modern graph-based IDS research often equates larger, deeper, black-box GNNs with better detection. In real-world security operations, that approach fails on three fronts:
1. **Opaque Decisions:** Security analysts cannot trust or audit a `60K+`-parameter black-box alert during an incident.
2. **Edge & Gateway Constraints:** Embedded routers, IoT gateways, and CPU-only appliances cannot afford heavy multi-hop GNNs or datacenter GPUs.
3. **Chronological & Drift Fragility:** Over-parameterized models memorize static splits and collapse under streaming concept drift.

**AnchorIDS** flips this paradigm: a compact, physically grounded **`< 5K`-parameter (`18.76 KB`)** architecture with **built-in explainability** at every stage:
1. **1-Hop Degree-Scaled Spatial GAT (`h=22, head_dim=12`):** Captures local host-interaction structure in a single message-passing layer without deep over-smoothing.
2. **Asymmetric Flow-Degree Pooling (`62 -> 22`):** Combines endpoint embeddings (`h_u, h_v`), `15-D` transport features, and `3-D` directed degree asymmetry (`log1p(deg_out)`, `log1p(deg_in)`, `deg_diff`) to separate scanners, victims, and normal clients.
3. **Compact Multi-Scale Flow Conditioning (`CompactMFC_FiLM`) + Causal GRU (`d_h=6`):** Modulates flow representations using 10-second snapshot context (`[g_mean, g_attn]`) across consecutive windows.
4. **3-Prototype Benign Hyperspherical Cosine Head (`K_b=3`):** Models multi-modal benign traffic using 3 learnable prototypes with a learnable temperature `τ` and Continuous Power-Law Focal Loss ($\gamma=1.5, \alpha=0.35$).

---

## 2. Parameter Budget (`models/anchorids.py`)

![AnchorIDS Architecture](../assets/anchorids_architecture.png)

| Module | Configuration | `C = 5` (`NF-BoT-IoT`) | `C = 10` (`UNSW`, `ToN`) | `C = 13` (`Edge-IIoT`) | `C = 15` (`CIC-IDS2018`) |
|---|---|---:|---:|---:|---:|
| `spatial_encoder` | 1L, 1H, `head_dim=12`, `h=22` | 846 | 846 | 846 | 846 |
| `flow_pooling` | `cat[h_u, h_v, e_15, deg_3]` (`62 -> 22`) | 1,914 | 1,914 | 1,914 | 1,914 |
| `mfc_film` | `CompactMFC_FiLM` (`film_h=8`, `proto_dim=4`) | 665 | 665 | 665 | 665 |
| `temporal_adapter` | `GRUCell(44, 6)` + `Linear(6, 22)` + gate | 1,091 | 1,091 | 1,091 | 1,091 |
| `temp_attn` | `Linear(22, 1)` snapshot attention | 22 | 22 | 22 | 22 |
| `classifier` | `HingeMultiProtoBenignHead` (`K_b=3`, learnable `τ`) | 155 | 265 | 331 | 375 |
| **Total Trainable Params** | **All modules combined** | **4,693** | **4,803** | **4,869** | **4,913** |

---

## 3. Built-in Explainability (XAI)

Unlike opaque multi-layer GNNs that require post-hoc approximations, every stage of [models/anchorids.py](../models/anchorids.py) exposes directly inspectable quantities for SOC triage:

| Stage | Inspectable Signal | Security / Analyst Meaning |
|---|---|---|
| **Spatial Graph** | 1-Hop `DegreeScaledGATConv` Attention ($\alpha_{ij}$) | Attributes *which neighbor hosts* influenced an endpoint's representation without multi-hop over-smoothing. |
| **Host Role** | Directed Degree Asymmetry (`deg_asym`) | Explicit `log1p(deg_out)`, `log1p(deg_in)`, and `deg_diff` expose scanner, victim, and normal client roles. |
| **Transport** | `CompactMFC_FiLM` ($\gamma, \beta$, `gate`) | Per-flow FiLM scale/bias and gating values show how transport descriptors (`static_desc`, `proto_idx`) modulate each flow. |
| **Temporal** | Snapshot Attention (`temp_attn`) & `residual_gate` ($\alpha$) | Quantifies how much historical `GRUCell` (`d_h=6`) context contributed versus the current 10s window. |
| **Decision** | `HingeMultiProtoBenignHead` Cosine Similarity | Geometric distances (`zn @ pn.t() / tau`) from each flow to $K_b=3$ Benign sub-prototypes versus each attack-class prototype. |

Run [scripts/eval_xai_faithfulness.py](../scripts/eval_xai_faithfulness.py) (`python scripts/eval_xai_faithfulness.py --dataset Edge-IIoTset`) to measure prototype margins (`+0.2490` on Benign, `+0.6075` on Attack) and top-$k$ feature deletion sensitivity (top-3 attributed drop `0.2872` / flip `26.48%` vs. random-3 drop `0.2831` / flip `27.28%`).
