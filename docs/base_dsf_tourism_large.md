# Tourism Large: DSF on improved base CLOVER

Changing from recency sampling to uniform training-window sampling reduces mean
overall sCRPS by **1.20%** on the official 2016 forecast, winning on four of five
matched seeds. Everything else is unchanged, including the DSF head, architecture,
2,000 training steps and 1,000 forecast draws. Seed standard deviation falls by
about 48%.

| Configuration | Mean overall sCRPS | Seed standard deviation |
|---|---:|---:|
| Current improved base + DSF, recency sampling | 0.122794 | 0.001197 |
| Selected improved base + DSF, uniform sampling | **0.121319** | **0.000623** |

All means use seeds 0–4; standard deviations use `ddof=0`. The comparison uses a
fresh five-seed baseline, rather than reusing older Tourism Large results from
different configurations.

## Scores by hierarchy level

| Level | Recency baseline | Uniform sampling | Change |
|---|---:|---:|---:|
| Country | 0.035212 | 0.036976 | 5.01% higher |
| State | 0.059745 | 0.061930 | 3.66% higher |
| Zone | 0.106244 | 0.105644 | 0.56% lower |
| Region | 0.150070 | 0.149112 | 0.64% lower |
| Country / Purpose | 0.069946 | 0.068104 | 2.63% lower |
| State / Purpose | 0.115194 | 0.112341 | 2.48% lower |
| Zone / Purpose | 0.187051 | 0.182533 | 2.42% lower |
| Region / Purpose | 0.258889 | 0.253915 | 1.92% lower |

Lower scores are better. The overall improvement comes with worse country and
state scores. The other six hierarchy levels improve in mean sCRPS. Region,
Zone/Purpose and Region/Purpose improve on all five seeds.

## Model and evaluation

Tourism Large contains 228 months, from January 1998 through December 2016, with
304 bottom-level series and 555 series across eight hierarchy levels. Each forecast
covers 12 months.

The baseline uses a 24-month lookback, a 32-unit cross-series mixer, normalized
aggregate histories, historical month indicators, seasonal anchor lags of 12 and
24 months, and `seasonal_standard` scaling. It has 867,104 parameters. Training uses
CRPS, stratified draws and 2,000 steps. Evaluation uses 1,000 stratified forecast
draws and the repository's quantile sCRPS estimator. Lower scores are better.

The baseline's recency sampler has `sampler_mix=0.85`, `sampler_beta=0` and
`recency_halflife=0.15`. The selected setting changes only
`train.window_sampler=uniform`; the model remains core `CLOVER` with
`model.head=normalizing_flow`. No Pi/HSVP or copula model is used.

| Fit | Training ends | Checkpoint validation | Forecast |
|---|---|---|---|
| Historical, offset 36 | December 2011 | 2012 | 2013 |
| Historical, offset 24 | December 2012 | 2013 | 2014 |
| Final, offset 0 | December 2014 | 2015 | 2016 |

Candidate selection used seeds 10–13 on the two historical years. The final
comparison uses seeds 0–4. The final validation and test periods were excluded from
the historical search. Each setting was screened on two fits; the top two settings
and baseline were confirmed on two additional fits. The minimum four-fit historical
mean selected the final setting before final candidate evaluation began.

## Search results

| Setting | Screening mean sCRPS, two fits |
|---|---:|
| Uniform sampling | **0.133658** |
| Uniform sampling + four snapshots | 0.134190 |
| Baseline | 0.136511 |
| Four snapshots | 0.136825 |
| No mixer + four snapshots | 0.137792 |
| 16-unit mixer + four snapshots | 0.138040 |
| 36-month history and three annual anchor lags | 0.138943 |
| Hybrid CRPS + normalized energy regularization | 0.215104 |

Snapshot settings pool 250 samples from each of four 500-step cycles, preserving
the 1,000-draw evaluation budget. Every screening fit trained for 2,000 steps.

| Confirmed setting | Combined historical mean, four fits |
|---|---:|
| Uniform sampling | **0.133591** |
| Uniform sampling + four snapshots | 0.134619 |
| Baseline | 0.136198 |

Uniform sampling reduces the combined historical mean by 1.91%. Its historical
gain is concentrated in 2013; it is slightly worse on 2014. The selected setting
was frozen before final evaluation and reduced the 2016 mean by 1.20%.

## Reproduction

Run the selected setting from the repository root:

```powershell
python -m cli --dataset tourism_large --seeds 0 1 2 3 4 --threads 1 --out results/tourism_large_dsf_uniform_repeat --set model.head=normalizing_flow --set train.window_sampler=uniform
```

Repeat the search using this study's saved baseline directory:

```powershell
python scripts/tune_base_dsf.py --datasets tourism_large --workers 6 --out results/tourism_large_dsf_search_repeat --baseline results/tourism_large_base_dsf_20261216/baseline
```

The search skips completed jobs when resumed with the same output directory.
`--plan-only` validates and saves the plan without training. Dataset defaults and
the earlier four-dataset result files are unchanged.

## Artifacts and checks

All local study files are in `results/tourism_large_base_dsf_20261216/`:

- `baseline/manifest.json`, `baseline/scores.jsonl`, `baseline/summary.csv`: fresh
  five-seed baseline with resolved config and dataset hashes.
- `plan.json`: frozen candidate configurations, environment and source/data hashes.
- `runs.jsonl`: every screening, confirmation and final candidate fit, including
  scores, resolved config, evaluated indices and training metadata.
- `screening_summary.csv`: all eight screening means.
- `historical_summary.csv`: screening and confirmation means by setting.
- `selected.json`: frozen choice, overrides and historical ranking.
- `summary.csv`, `report.md`: final per-level comparison and report.
- `per_seed_comparison.csv`: matched final scores by seed and hierarchy level.
- `validation_notes.json`: completed-fit counts and verification results.
- `tune_base_dsf_used.py`: exact tuning script used, matching the saved source hash.

Fourteen relevant checks passed: tuning protocol and candidate-budget tests,
layering checks, and Tourism Large config/data-path checks. Ruff check and format
check passed for the updated Python files. All 32 completed fits have finite scores
and ran for 2,000 steps. All 27 screening/confirmation/final candidate fits have
exactly 1,000 forecast draws. The five final configs differ from the baseline only
in the window sampler; model parameter counts remain 867,104. Source and dataset
hashes match the saved plan.

These are exploratory comparisons on an existing benchmark. Previous results for
this dataset were already known; seed variation alone does not establish gains on
new forecast periods.
