# ORCHID: Supplementary Code and Reproducibility Guide

Anonymous supplementary code for **ORCHID: Breaking Spurious Dependence in Coherent Probabilistic Forecasting via Multi-Resolution Subspace Reparameterization**.

## 1. Repository Layout

All ORCHID source code, unit tests, synthetic data generators, experiment runners, and automated table/figure scripts are self-contained in this directory:

- `basis.py`: Scale-weighted multi-resolution orthonormal hierarchy basis $Q_{\tilde{S}} = [Q_0, \dots, Q_{M-1}, Q_{\mathrm{con}}] \in O(N_b)$, exact Theorem 1 covariance identifiability via $\mathrm{rank}((SS^\top)^{\odot 2})$, and basis zero-leakage invariant checks.
- `network.py`: `OrthoConfig`, `ModeInnovationEncoder`, `OrthoCLOVER` (Gaussian copula ablation), and flagship `OrthoDSFCLOVER` (Sklar copula–flow architecture pairing identity-initialized shared Deep Sigmoid Flow marginals with the orthogonal subspace copula).
- `losses.py`: Trend-invariant mode innovation statistics, scale-normalized Energy Score (`subspace_energy_score`), and `OrthoTrainer` (optimizes $\mathcal{L}_{\mathrm{ORCHID}}$, validates strictly on hierarchical sCRPS).
- `bench.py`: Deterministic single-threaded multi-worker benchmark runner with JSONL resume support.
- `baselines.py`: Unified rolling-origin baseline runner (`AutoETS-BU`, `AutoETS-MinT`, `AutoETS-PermBU`, `HierE2E`, `EmpCorr`).
- `synthetic_3regime.py`: Generates the three-regime $I(1)$ synthetic benchmarks (`synth_neg`, `synth_pos`, `synth_mixed`).
- `audit_datasets.py`: Exact Theorem 1 covariance nullspace audit across public hierarchies.
- `stats_report.py`: Paired two-sided Wilcoxon signed-rank tests with Holm-Bonferroni correction.
- `make_tables.py`, `make_arch_fig.py`, `make_figures.py`, `make_heatmap_fig.py`, `make_spectrum_fig.py`: Automated generators for all paper tables and figures.
- `tests/`: Unit test suite (23 tests verifying basis orthogonality, zero-leakage $\le 1.65 \times 10^{-14}$, Theorem 1 rank & opposite-sign equivalence, Proposition 1 sign switching & marginal preservation, scale-heterogeneity invariance, DSF identity initialization, exact coherence, and gradient flow).

## 2. Environment and Determinism

Tested with Python 3.12 (CPU-only):
- `torch`, `numpy`, `scipy`, `pandas`, `matplotlib`, `pyyaml`
- `statsforecast`, `hierarchicalforecast`, `statsmodels` (statistical baselines)
- `pytest`, `ruff` (testing & linting)

Every neural worker pins `torch.set_num_threads(1)` and `torch.use_deterministic_algorithms(True, warn_only=True)`. Universal ORCHID hyperparameters fixed across all benchmarks (zero per-dataset tuning):
- Shared per-horizon Deep Sigmoid Flow: $K_{\mathrm{flow}} = 8$, $a_{\min} = 0.1$ (initialized at exact identity $T(g) = g$)
- Subspace copula: $K_{\mathrm{sub}} = 8$, mode encoder hidden width $32$, depth/horizon embedding dim $8$, empirical-Bayes prior $\kappa = 8.0$, composite energy weight $\lambda = 0.25$

## 3. Quick Verification (Tests & Theorem 1 Audit)

```bash
# Run all 23 unit tests + repository layering check (~2s)
python -m pytest experiments/ortho_clover/tests tests/test_layering.py -q

# Exact Theorem 1 Hadamard-square nullspace audit across public hierarchies
python -m experiments.ortho_clover.audit_datasets
```

## 4. Reproducing All Experiments

All JSONL logs from the paper are already saved under `experiments/ortho_clover/results/`. Runners automatically skip completed `(dataset, variant, seed)` entries; delete or change `--out` to re-run from scratch.

### Main 8-Benchmark Rolling-Origin Suite (Tables 3, 4, 5, 6, 7, 8, 9)

```bash
# 1. Core 7 benchmarks (10 paired seeds): CLOVER & Gaussian ORCHID ablation
python -m experiments.ortho_clover.bench \
  --datasets prison tourism_small synthetic_ric \
  --variants base ortho --seeds 0 1 2 3 4 5 6 7 8 9 \
  --workers 6 --out experiments/ortho_clover/results/roll_main.jsonl

python -m experiments.ortho_clover.bench \
  --datasets labour aus_retail wiki2 --origins 4 \
  --variants base ortho --seeds 0 1 2 3 4 5 6 7 8 9 \
  --workers 6 --out experiments/ortho_clover/results/roll_main.jsonl

python -m experiments.ortho_clover.bench \
  --datasets traffic --origins 7 \
  --variants base ortho --seeds 0 1 2 3 4 5 6 7 8 9 \
  --workers 6 --out experiments/ortho_clover/results/roll_main.jsonl

# 2. Core 7 benchmarks (10 paired seeds): Flagship Unified ORCHID (Sklar-DSF)
python -m experiments.ortho_clover.bench \
  --datasets prison tourism_small synthetic_ric \
  --variants ortho_dsf --seeds 0 1 2 3 4 5 6 7 8 9 \
  --workers 6 --out experiments/ortho_clover/results/roll_dsf.jsonl

python -m experiments.ortho_clover.bench \
  --datasets labour aus_retail wiki2 --origins 4 \
  --variants ortho_dsf --seeds 0 1 2 3 4 5 6 7 8 9 \
  --workers 6 --out experiments/ortho_clover/results/roll_dsf.jsonl

python -m experiments.ortho_clover.bench \
  --datasets traffic --origins 7 \
  --variants ortho_dsf --seeds 0 1 2 3 4 5 6 7 8 9 \
  --workers 6 --out experiments/ortho_clover/results/roll_dsf.jsonl

# 3. 555-series Tourism-Large (5 seeds, 4 rolling origins)
python -m experiments.ortho_clover.bench \
  --datasets tourism_large --origins 4 \
  --variants base ortho --seeds 0 1 2 3 4 \
  --workers 5 --out experiments/ortho_clover/results/roll_large.jsonl

python -m experiments.ortho_clover.bench \
  --datasets tourism_large --origins 4 \
  --variants ortho_dsf --seeds 0 1 2 3 4 \
  --workers 5 --out experiments/ortho_clover/results/roll_dsf_large.jsonl

# 4. External baselines (AutoETS-BU/MinT/PermBU, EmpCorr [5 seeds], HierE2E [3 seeds])
python -m experiments.ortho_clover.baselines \
  --datasets labour aus_retail prison tourism_small tourism_large traffic wiki2 synthetic_ric \
  --family ets --workers 6 --out experiments/ortho_clover/results/baselines.jsonl

python -m experiments.ortho_clover.baselines \
  --datasets labour aus_retail prison tourism_small tourism_large traffic wiki2 synthetic_ric \
  --family ric --seeds 0 1 2 3 4 --workers 6 --out experiments/ortho_clover/results/baselines.jsonl

python -m experiments.ortho_clover.baselines \
  --datasets labour aus_retail prison tourism_small tourism_large traffic wiki2 synthetic_ric \
  --family hiere2e --seeds 0 1 2 --workers 6 --out experiments/ortho_clover/results/baselines.jsonl
```

### Ablations, Synthetic Regimes, MLP Backbone, and Stress Tests

```bash
# Eight-arm mechanism ablation (Table 2)
python -m experiments.ortho_clover.bench \
  --datasets labour prison synthetic_ric \
  --variants base base_es ortho_hcrps ortho_k0 ortho_level ortho \
  --seeds 0 1 2 --workers 6 --out experiments/ortho_clover/results/gonogo_v2_3ds.jsonl

python -m experiments.ortho_clover.bench \
  --datasets traffic \
  --variants base base_es ortho_hcrps ortho_k0 ortho_level ortho \
  --seeds 0 1 2 --workers 6 --out experiments/ortho_clover/results/gonogo_v2_traffic.jsonl

python -m experiments.ortho_clover.dsf_diagnostic

# Three-regime synthetic proof-of-concept (Table 10)
python -m experiments.ortho_clover.synthetic_3regime
python -m experiments.ortho_clover.bench \
  --datasets synth_neg synth_pos synth_mixed \
  --variants base base_es ortho_k0 ortho \
  --seeds 0 1 2 3 4 --workers 6 --out experiments/ortho_clover/results/synth_3regime.jsonl

# Backbone-agnostic MLP encoder check (Table 11)
python -m experiments.ortho_clover.bench \
  --datasets labour prison synthetic_ric traffic \
  --variants base ortho --set model.encoder=mlp \
  --seeds 0 1 2 --workers 6 --out experiments/ortho_clover/results/backbone_mlp.jsonl

# Parameter-matched capacity control
python -m experiments.ortho_clover.bench \
  --datasets labour prison synthetic_ric \
  --variants base_matched --seeds 0 1 2 3 4 \
  --workers 6 --out experiments/ortho_clover/results/matched_capacity.jsonl

# Sparse 500-leaf stress test (Police, 676 series)
python -m experiments.ortho_clover.bench \
  --datasets police --variants base ortho \
  --seeds 0 1 2 --workers 3 --out experiments/ortho_clover/results/police_scale.jsonl
```

## 5. Regenerating Tables, Figures, Stats, and Paper PDF

```bash
# Paired Wilcoxon + Holm-Bonferroni statistical report
python -m experiments.ortho_clover.stats_report \
  experiments/ortho_clover/results/roll_main.jsonl \
  experiments/ortho_clover/results/roll_large.jsonl \
  experiments/ortho_clover/results/roll_dsf.jsonl \
  experiments/ortho_clover/results/roll_dsf_large.jsonl \
  --variants ortho_dsf --metrics scrps energy variogram

# Regenerate all 10 LaTeX tables and sync to docs/ortho_clover/tables/
python -m experiments.ortho_clover.make_tables

# Regenerate all figures and sync to docs/ortho_clover/figures/
python -m experiments.ortho_clover.make_arch_fig
python -m experiments.ortho_clover.make_figures
python -m experiments.ortho_clover.make_heatmap_fig
python -m experiments.ortho_clover.make_spectrum_fig

# Compile manuscript
cd docs/ortho_clover
pdflatex paper.tex && bibtex paper && pdflatex paper.tex && pdflatex paper.tex
```
