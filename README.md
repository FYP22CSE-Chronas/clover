# CLOVER

Coherent probabilistic forecasting for hierarchical time series.

The network emits `mu`, `sigma` and `K` factor loadings at the bottom level. Samples are
drawn by reparameterization — `mu + sigma * z + F @ eps` — clipped to non-negative, then
aggregated through the fixed aggregation matrix `S`. Every forecast therefore satisfies
the hierarchy constraints by construction, and the CRPS objective is computed on the
aggregated samples, so training optimizes the coherent distribution directly rather than
reconciling afterwards.

## Install

```bash
pip install -r requirements.txt
```

Everything runs from the repository root; there is no package to install.

## Run

```bash
python -m cli --dataset tourism_small --seeds 0 1 2
python -m cli --dataset traffic --seeds 0 --set train.batch_size=32
python -m cli --dataset labour --seeds 0 --set model.sigma_activation=exp
python -m cli --dataset favorita --seeds 0 --threads 4
```

`--set` takes typed dotted paths validated against the dataclass fields, so ablations
never require editing a config file; a path naming no field is an error. Results go to
`--out` (default `results/`): one CSV of mean/std per level, one JSON per seed.

## Compare the Gaussian baseline with the original CLOVER paper

```powershell
New-Item -ItemType Directory -Force results
curl.exe -fL https://nixtla-public.s3.amazonaws.com/datasetsforecast/OldTraffic.zip -o results/OldTraffic.zip
python -m zipfile -e results/OldTraffic.zip results
python scripts/reproduce_clover.py --datasets labour traffic tourism_small tourism_large wiki2 --traffic-dir results/OldTraffic
```

The benchmark trains five independent seeds, scores the final test window, and
compares the overall mean with the published CLOVER (CRPS) mean and confidence
interval.
Per-level CSVs and per-seed JSONs go to `results/clover_table3`.
[CLOVER v4, Table 3](https://arxiv.org/pdf/2307.09797v4#page=8)

The benchmark uses raw summed CRPS for training, adds historical month indicators
for Tourism-L, and uses the reported weekend and Saturday-proximity covariates for
Traffic. The archived Traffic CSVs reproduce the 120/120/126 block sizes described
in Appendix D. The archive contains 99 replayed days. Its December 31 test
observation repeats the April 8 training observation across all 207 series.
Omitting `--traffic-dir` uses the repository's cleaned 267-day series and its
September 30 test observation. Use `--as-configured` to measure the existing model
settings with the same seeds. The benchmark uses the Table 2
12-month Labour horizon and the local seeds 0–4.
[CLOVER v4, Table 2 and Appendix D](https://arxiv.org/pdf/2307.09797v4)

To include Favorita, build its panel from the Kaggle training CSV as described in
[the dataset guide](docs/datasets.md#favorita), then use `--datasets favorita`.

## Structure

```
config.py        every config dataclass + YAML loading
registry.py      name -> factory, one instance per swappable interface
contracts.py     tensor contracts exchanged across layers
cli.py           command line entry point

model/           the model itself: pure torch, no pandas, no I/O
  blocks.py        MLP and dilated causal convolution primitives
  encoders.py      history -> per-series summary
  mixers.py        cross-series mixing over the hierarchy
  decoders.py      context -> one feature vector per horizon
  heads.py         features -> factor-model parameters
  network.py       CLOVER, composing the four above
  distribution.py  reparameterized sampling and coherent aggregation
  normalization.py per-window scaling and its exact inverse

training/        objectives, sCRPS estimators, the training loop
  losses.py  metrics.py  trainer.py

data/            everything data: the loading code and the datasets themselves
  dataset.py       HierarchicalDataset, ExogenousFeatures
  csv_source.py    the data.csv / agg_mat.csv pair loader
  panel.py         PanelDataset, for many hierarchies sharing one S
  favorita.py      the Favorita panel loader
  hierarchy.py     level slices and the masks derived from them
  windows.py       rolling windows and the split strategies
  features/        registered exogenous feature builders
  raw/<name>/      the seven CSV-pair datasets
  favorita/        Favorita CSVs, plus the built panel/

pipeline/        composition root: config -> data -> model -> train -> eval
configs/         default.yaml + one file per dataset
scripts/         one-off data preparation
tests/           124 tests, ~17s, no network
docs/            design-decision records
```

The dependency rule, enforced by [tests/test_layering.py](tests/test_layering.py):

| layer | may import |
|---|---|
| `config`, `registry`, `contracts` | nothing else in the repo |
| `model/` | the leaf modules only |
| `training/` | leaf modules, `model/` |
| `data/` | the leaf modules only |
| `pipeline/` | everything |

`model/` contains no dataset name, column-name parsing, level slice or calendar logic.
`data/` never imports the model and never imports torch. Only `pipeline/` imports both.

Seven of the eight datasets are a single hierarchy over one calendar. Favorita is a
*panel* — 4,036 item hierarchies sharing one 93×54 `S` — handled by
[data/panel.py](data/panel.py) and
[pipeline/panel_runner.py](pipeline/panel_runner.py). The model and
trainer are the same objects either way: a panel window is still one `[L, Nb]` history
and one `[h, Nb]` target, and the batch axis indexes `(item, date)` pairs rather than
dates alone.

## Configure

`configs/datasets/<name>.yaml` merged over `configs/default.yaml`, parsed into frozen
dataclasses. An unknown key raises rather than being silently ignored.

Adding a dataset is one config file, plus one small feature module only if its
bottom-series names need custom parsing — six of the seven single hierarchies need
none. See [IMPLEMENTATION.md](IMPLEMENTATION.md).

## Cointegration

Hierarchy series that share a long-run equilibrium can be told so. A `features.history`
block estimates cointegrating vectors on the training rows and feeds the equilibrium
errors `beta^T y_t` to the encoder as a history channel; `model.error_correction_skip`
adds a zero-initialized, per-horizon affine map from the last equilibrium error to `mu`,
the forecast function of a vector error-correction model:

```bash
python -m cli --dataset labour --seeds 0 1 2 \
  --set model.error_correction_skip=true \
  --set "features.history=[{type: equilibrium_error, rank: 1, level: Gender/Geography}]"
```

`level` tests siblings under each node of that level jointly (here employed vs.
unemployed within every gender and region); omitting it tests all bottom series in one
Johansen problem, which needs `ridge` once there are more series than training rows.
The fit never sees validation or test rows.

`model.trend_factors: k` reserves the first `k` of the `K` factor loadings for common
stochastic trends: they are projected onto the orthogonal complement of the estimated
cointegrating vectors (in raw units, per window) and grow with the horizon, so
predictive variance accumulates along the trends and stays bounded along the
equilibrium relations. `data.split: {strategy: rolling, origins: k}` scores the last
`k` non-overlapping horizons instead of one, which is needed to tell a small gain from
seed noise. `scripts/bench_cointegration.py` runs baseline against these variants and
reports a validation-gated choice; `scripts/build_synthetic_coint.py` generates a
hierarchy that is cointegrated by construction.

## Swap components

Encoder, cross-series mixer, decoder and distribution head each sit behind a small
interface and are selected by config string:

```yaml
model:
  encoder: mlp          # or dilated_conv
  mixer: identity       # or cross_series_mlp
```

Adding an encoder is an `@ENCODERS.register("name")` decorator on an `nn.Module` — no
edit to the model class.

## Test

```bash
python -m pytest
python -m ruff check . && python -m ruff format --check .
```

Covered per layer: the layering rule itself, forward shapes with and without each
exogenous block, exact coherence of sampled forecasts, the disabled mixer as a true
identity passthrough, CRPS against the closed-form Gaussian, normalization round-trip,
split disjointness, the anchor leakage guard, config strictness across all eight
datasets, the panel shape contracts, and end-to-end runs producing a finite sCRPS.

## Data

Code and datasets share one `data/` folder: the loaders sit at its top level, the files
they read sit under `data/raw/<name>/` and `data/favorita/`. Build the Favorita panel
once with:

```bash
python scripts/build_favorita_panel.py
```

See [docs/datasets.md](docs/datasets.md) for what each dataset is and where it came
from.

## Docs

- [README_NON_GAUSSIAN_MARGINALS.md](README_NON_GAUSSIAN_MARGINALS.md) — Comprehensive benchmark results for all non-Gaussian marginals: Fixed parametric marginals (Gaussian, Skew-$t$, GMM) and Learned marginals (Gaussian, DSF, Copula Spline, Copula Flow).
- [results_summary.md](results_summary.md) — CLOVER vs classical baselines (ARIMA, Seasonal Naive, Naive) on new hierarchical datasets.
- [IMPLEMENTATION.md](IMPLEMENTATION.md) — conventions to follow when extending this
  codebase.
- [docs/datasets.md](docs/datasets.md) — the eight datasets, their level slices,
  features, splits and provenance.

The model is a plain `torch.nn.Module` with no forecasting-framework dependency.
