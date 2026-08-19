# Lithology from Drilling Data

Companion code and data for the manuscript on **cross-well while-drilling lithology identification** using raw drilling parameters, LWD gamma ray, and multiscale wavelet representations of drilling responses.

The central question of this study is not "which network is largest", but:

> Cross-well lithology identification depends not only on *what* the drilling parameters are, but also on *how they vary across depth scales*.

All experiments use a fixed, deliberately simple Transformer sequence encoder. The only experimental variable is the **input representation**:

| Representation | Content | Input dim |
|---|---|---:|
| GR | LWD gamma ray (GRCFM) | 1 |
| DP | 15 raw drilling parameters | 15 |
| GR+DP (Baseline) | geophysical observation + raw drilling state | 16 |
| GR+DP+D1 | + level-1 detail coefficients (Sym8, level-2) | 31 |
| GR+DP+D2 | + level-2 detail coefficients (Sym8, level-2) | 31 |
| GR+DP+Full | + A2 + D2 + D1 coefficients | 61 |

## Key findings (frozen experimental results)

- **Cross-well generalization gap.** A DP-only model reaches 95.9% accuracy under a conventional random split, but only 80.3% / 64.7% / 62.7% on the unseen wells F11A / F11T2 / F15D. Random splitting substantially overestimates deployable performance.
- **Scale-dependent transferability.** Under a strict matched-dimension comparison (31 channels), the intermediate-scale representation D2 gives the highest and most stable three-well mean accuracy (76.2 ± 0.8% over seeds 42/123/2024), while D1 provides no average gain over the baseline (70.9 ± 2.5% vs 71.1 ± 1.1%). The D2-over-D1 ordering holds for every seed.
- **Transition-localized gain.** Wavelet-derived improvements are concentrated near lithological boundaries: mean ΔWeighted-F1 (Full − Baseline) is +0.050 / +0.094 / +0.104 within ±1 / ±3 / ±5 m of true boundaries, but −0.018 in formation interiors.
- **Conditional transferability.** The full multiscale representation improves F11A and F15D but degrades F11T2 (−8.4 percentage points, seed 42), driven by decision-structure collapse of the two dominant lithologies (Limestone ΔF1 = −0.147, Claystone ΔF1 = −0.085). Multiscale discriminability does not guarantee cross-well transferability.

## Data

`data/` contains eight wells sampled at approximately 1 m along depth:

| Well | Role | Depth interval (m) | Samples | Lithology classes |
|------|------|--------------------|--------:|:-----------------:|
| F1 | source only | 1356–3624 | 2261 | 5 |
| F1A | source only | 2621–3674 | 1046 | 4 |
| F1B | source only | 2618–3457 | 839 | 4 |
| F1C | source only | 3057–4082 | 1026 | 4 |
| F11B | source only | 2586–4759 | 2173 | 6 |
| F11A | target (unseen) | 2591–3751 | 1146 | 5 |
| F11T2 | target (unseen) | 1366–4551 | 3157 | 6 |
| F15D | target (unseen) | 1381–4673 | 3286 | 5 |

Each CSV row contains:

- `TDEP` — measured depth (m)
- `GRCFM` — LWD gamma ray
- 15 drilling parameters: `ROPA, HKLA, WOBA, TQA, RPMB, SPPA, TVA, MFOA, MFIA, BDTI, BDDI, BRTI, BRVC, TCTI, GASA` (rate of penetration, hook load, weight on bit, torque, rotary speed, standpipe pressure, mud-flow and gas variables; see CSV headers)
- `LITH` — lithology label: 0 Claystone, 1 Limestone, 2 Dolomite, 3 Sandstone, 4 Chalk, 5 Coal, 6 Siltstone, 7 Marl

Note: Dolomite (29 samples) and Coal (4 samples) are sparsely represented across the whole dataset; per-class metrics for these lithologies are statistically fragile.

## Repository structure

```
├── data/                  # 8 well CSVs (TDEP / GRCFM / 15 DP / LITH)
├── src/                   # core library modules
│   ├── data_processing.py     # loading, median/IQR statistics, Sym8 wavelet features
│   ├── transformer_sample.py  # SimpleTransformerClassifier
│   └── utils.py
├── experiments/           # paper experiment pipeline (all fixed-protocol runs)
│   ├── exp_pipeline.py            # shared pipeline: windows, scaler, training, metrics
│   ├── run_all.py                 # Experiment A (cross-well gap) + B (feature ablation)
│   ├── run_scale_ablation.py      # D1 / D2 scale-wise ablation
│   ├── run_seed_robustness.py     # multi-seed robustness (Baseline / D2 / Full)
│   ├── run_d1_multiseed.py        # multi-seed robustness (D1)
│   ├── analyze_*.py               # result tables, transition-zone analysis, per-class ΔF1
│   ├── boundary_case.py           # representative boundary case mining
│   └── plot_*.py / make_paper_figures.py
├── requirements.txt
└── LICENSE (Apache-2.0)
```

## Installation

```bash
pip install -r requirements.txt
```

Python ≥ 3.9 with PyTorch (CPU works; GPU recommended for the full experiment suite).

## Reproducing the experiments

All runners are resumable: finished runs are detected via `results/preds/<tag>.csv` + `results/metrics/<tag>.json` and skipped.

```bash
# Experiment A (cross-well gap) + Experiment B (5 feature configurations × 3 unseen wells)
python experiments/run_all.py

# Scale-wise ablation: GR+DP+D1 / GR+DP+D2 (seed 42)
python experiments/run_scale_ablation.py

# Multi-seed robustness (seeds 123, 2024; seed 42 reused)
python experiments/run_seed_robustness.py
python experiments/run_d1_multiseed.py

# Analysis tables and figures (pure post-processing, no training)
python experiments/analyze_results.py          # Experiment A/B tables + all_predictions.csv
python experiments/analyze_transition.py       # Experiment C transition-zone analysis
python experiments/analyze_scale_ablation.py   # scale ablation tables
python experiments/analyze_seed_robustness.py  # 3-seed mean ± std
python experiments/analyze_d1_multiseed.py     # 4-configuration multi-seed comparison
```

### Protocol guarantees (enforced in `experiments/exp_pipeline.py`)

- The target well never participates in training, validation, scaler fitting, or hyperparameter selection.
- Scalers (median/IQR) are fit on the seven training wells only.
- Windows are causal (length 60, step 1): the label at depth *z* uses only samples at or before *z*; windows never cross well boundaries.
- Wavelet features: Sym8, 2-level decomposition, computed per window; coefficients are not re-standardized.
- Fixed model for all runs: 2-layer Transformer encoder, hidden dim 32, dropout 0.2, batch size 32, Adam (lr 1e-3, weight decay 1e-5), 200 epochs, best epoch selected on a 15% stratified validation split inside the training wells (split fixed at `random_state=42`; the seed argument only controls model initialization and batch order).

## License

Apache License 2.0 (see `LICENSE`). If you use this code or data in academic work, please cite the associated manuscript (citation to be added upon publication).

## Contact

Ye Liu — yeliu@xsyu.edu.cn
