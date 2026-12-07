# 5-Dataset Component-Wise Ablation Study

← [Back to README](../README.md)

Evaluated via [scripts/run_ablation.py](../scripts/run_ablation.py) (Seed `42`, `50` epochs, early stopping patience `10` after `15` warmup epochs).

![5-Dataset Component-Wise Ablation](../assets/chart_ablation_5ds.png)

| Variant | `Edge-IIoTset` | `NF-UNSW-NB15` | `NF-ToN-IoT` | `NF-CSE-CIC-IDS2018` | `NF-BoT-IoT` | **5-DS Mean F1 / FAR** |
|---|---:|---:|---:|---:|---:|---:|
| **Full `AnchorIDS`** | `52.71% / 10.75%` | `38.41% / 0.15%` | `73.63% / 14.41%` | **`73.64%` / `0.40%`** | `72.05%` / **`29.25%`** | `62.09% / 10.99%` |
| `w/o DegreeScaledGAT` | `52.56% / 11.26%` | `33.56% / 1.32%` | `68.17% / 22.68%` | `68.59% / 0.48%` | `80.47% / 53.37%` | `60.67% / 17.82%` |
| `w/o CompactMFC_FiLM` | `52.44% / 10.68%` | `36.54% / 0.17%` | `74.08% / 17.38%` | `71.17% / 0.57%` | `80.27% / 52.44%` | `62.90% / 16.25%` |
| `w/o deg_asym` | `52.23% / 10.30%` | `38.92% / 0.09%` | `75.52% / 12.95%` | `64.61% / 0.40%` | `85.45% / 36.34%` | `63.35% / 12.02%` |
| `w/o Causal GRU` | `53.95% / 10.75%` | `38.43% / 0.11%` | `68.71% / 11.07%` | `67.95% / 0.28%` | `72.61% / 42.78%` | `60.33% / 13.00%` |
| `w/o 3-Proto Benign (kb=1)` | `53.65% / 9.20%` | `38.75% / 0.11%` | `75.49% / 9.09%` | `67.60% / 0.37%` | `80.73% / 36.81%` | `63.24% / 11.12%` |

## Key Takeaways
- Removing `DegreeScaledGAT` hurts `NF-UNSW-NB15` (`-4.85%` F1, `8.8×` worse FAR), `NF-ToN-IoT` (`-5.46%` F1, `+8.27%` FAR), `NF-CSE-CIC-IDS2018` (`-5.05%` F1), and nearly doubles `NF-BoT-IoT` FAR (`29.25% → 53.37%`).
- Removing `deg_asym` drops `NF-CSE-CIC-IDS2018` by `-9.03%` F1 (`73.64% → 64.61%`).
- Removing `Causal GRU` drops `NF-ToN-IoT` (`-4.92%` F1) and `NF-CSE-CIC-IDS2018` (`-5.69%` F1).
- On benign-minority `NF-BoT-IoT` (`~1.8%` benign), Full `AnchorIDS` achieves the lowest FAR (`29.25%` vs. `36.34%–53.37%`).
