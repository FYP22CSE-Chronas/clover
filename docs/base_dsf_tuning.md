# DSF tuning on improved base CLOVER

The historically selected settings reduce overall sCRPS on Wiki2, Labour and
Tourism Small relative to the previous improved-base DSF runs. The Traffic
candidate improves historical validation scores but worsens the official final-day
score. Keep the previous Traffic settings when optimizing that final-day benchmark.
Across all 27 reserved one-day forecast origins, the same fixed Traffic candidate
reduces overall sCRPS by 45.13% and wins on all five seeds.

All models use core `CLOVER` with `model.head=normalizing_flow`. There are no Pi,
HSVP or copula components in these runs. Dataset defaults have not been overwritten;
the overrides below reproduce the evaluated candidates explicitly.

## Final comparison

Five matched seed identifiers, 0–4. Mean overall sCRPS and population standard
deviation; lower is better. Positive reduction means the candidate improves on the
previous base + DSF result.

| Dataset | Previous base + DSF | Selected base + DSF | Reduction | Seeds won |
|---|---:|---:|---:|---:|
| Wiki2 | 0.245929 ± 0.006952 | 0.241393 ± 0.005342 | 1.84% | 3/5 |
| Traffic, final day | 0.016943 ± 0.001670 | 0.017792 ± 0.001186 | −5.01% | 2/5 |
| Labour | 0.007733 ± 0.000249 | 0.007317 ± 0.000039 | 5.38% | 5/5 |
| Tourism Small | 0.064324 ± 0.003621 | 0.063703 ± 0.000704 | 0.96% | 3/5 |

The improvements are overall scores, rather than improvements at every hierarchy
level. Wiki2's total-level score worsens by 6.61%, while its article-level score
improves by 4.60%. Tourism Small's country-level score worsens by 10.73%, while its
country/purpose score improves by 3.94%. Labour improves at every level.

Wiki2 uses a 64-unit cross-series mixer, four weekly anchor lags, mean-floor
scaling, stratified training draws and four snapshot cycles. It has 234,778
parameters, compared with 708,996 before.

Labour adds annual anchor lags of 12 and 24 months, centers on the latest annual
cycle with `seasonal_standard` scaling, and uses four 250-step snapshot cycles with
stratified training draws. Its overall seed standard deviation falls from 0.000249
to 0.000039.

Tourism Small removes the dense cross-series mixer and uses four 250-step snapshot
cycles with stratified training draws. It has 4,184 parameters, compared with
149,844 before. Its overall seed standard deviation falls from 0.003621 to 0.000704.

The Traffic candidate uses a 14-observation lookback, no dense cross-series mixer,
weekday-matched historical means and recent observed forecast-error correction.
Its four-seed historical score is 0.025217, versus 0.036943 for the baseline.
That historical gain does not transfer to the official final-day score.

## Selection protocol

The search and confirmation ran with
[`scripts/tune_base_dsf.py`](../scripts/tune_base_dsf.py). Seven settings per dataset
covered the baseline, stratified draws, snapshot pooling, normalized aggregates,
seasonal inputs, a compact or alternative-scaling model, and a hybrid CRPS/energy
objective.

Each setting was screened on two historical fits. The top two settings and baseline
were confirmed on two additional fits. The minimum four-fit historical mean selected
the final setting. Selection was frozen before any final fit completed.

- Wiki2: historical origin offsets 14 and 21 days.
- Labour: historical origin offsets 24 and 36 months.
- Tourism Small: historical origin offsets 8 and 12 quarters.
- Traffic: the original 120 training observations, the first 80 validation origins
  for checkpoints, and the last 40 validation origins for candidate selection.
- Screening and confirmation seeds: 10–13; final seeds: 0–4.

The final validation and test periods of the three `last_h` datasets were excluded
from candidate selection. Traffic's 27 reserved observations were excluded from
selection. All final forecasts use 1,000 samples: snapshot models pool 250 draws
from each of four checkpoints. Snapshot models train their full cycle schedule;
the original baseline can stop early, so training compute is not equalized.

The main experiment contains 56 screening fits, 24 confirmation fits and 20 final
fits. These are exploratory comparisons on the existing benchmark datasets; prior
baseline test scores were already known.

A secondary Wiki2 comparison was declared after screening showed uneven compact
model gains, before its final evaluation. Keeping the original architecture and
adding stratified draws plus four snapshots scores 0.242204 ± 0.003619, a 1.51%
reduction. It does not replace the historically selected compact model above.

## Traffic across the reserved period

After observing the final-day regression, we evaluated the same frozen weekday
preset at all 27 reserved one-step origins. No hyperparameters changed. Each model
was fitted once per seed; each origin used only the observations available before
that origin. The official final day was sampled first, followed by the other 26
origins, so its forecasts reproduce the primary comparison exactly.

| Level | Previous base + DSF | Selected base + DSF | Reduction | Seeds won |
|---|---:|---:|---:|---:|
| Overall | 0.040701 ± 0.002161 | 0.022334 ± 0.000289 | 45.13% | 5/5 |
| Total | 0.030303 | 0.010787 | 64.40% | 5/5 |
| Halves | 0.031370 | 0.012274 | 60.87% | 5/5 |
| Quarters | 0.032984 | 0.014750 | 55.28% | 5/5 |
| Lanes | 0.068146 | 0.051525 | 24.39% | 5/5 |

This follow-up establishes a different tradeoff from the final-day result. The
weekday preset performs substantially better across the full reserved period but
does not improve that particular final day. The 27-origin score pools CRPS and
target mass across dates before computing each seed's score; it is not a mean of
per-day ratios. The cached baseline is
`results/repro/traffic_performance_base.jsonl`. Its five official-day score vectors
match the previous baseline runs exactly; the follow-up's five official-day score
vectors also match the primary candidate runs exactly.

## Reproduction

Run from the repository root. The search is resumable and skips finished jobs.

```powershell
python scripts/tune_base_dsf.py --out results/base_dsf_tuning_repeat --workers 4
```

The default comparison reads the existing baseline manifest and scores from
`results/improved_base_dsf_20261216/`; use `--baseline` to point to another complete
baseline directory. Run `--plan-only` to validate and save the search plan without
training.

Run just the selected Wiki2 settings:

```powershell
python -m cli --dataset wiki2 --seeds 0 1 2 3 4 --threads 1 --out results/base_dsf_wiki2_repeat --set model.head=normalizing_flow --set model.cross_series_hidden=64 --set train.scaler=mean_floor --set train.train_stratified=true --set train.snapshot_count=4 --set eval.num_samples=250 --set 'features.future=[{type: dayofweek_dummies}, {type: seasonal_naive_anchor, lags: [7, 14, 21, 28]}]'
```

Run just the selected Labour settings:

```powershell
python -m cli --dataset labour --seeds 0 1 2 3 4 --threads 1 --out results/base_dsf_labour_repeat --set model.head=normalizing_flow --set train.max_steps=1000 --set train.train_stratified=true --set train.snapshot_count=4 --set eval.num_samples=250 --set train.scaler=seasonal_standard --set 'features.future=[{type: month_dummies}, {type: seasonal_naive_anchor, lags: [12, 24]}]'
```

Run just the selected Tourism Small settings:

```powershell
python -m cli --dataset tourism_small --seeds 0 1 2 3 4 --threads 1 --out results/base_dsf_tourism_small_repeat --set model.head=normalizing_flow --set model.cross_series_hidden=0 --set train.train_stratified=true --set train.snapshot_count=4 --set eval.num_samples=250
```

Run the fixed Traffic candidate on the final-day benchmark:

```powershell
python -m cli --dataset traffic --seeds 0 1 2 3 4 --threads 1 --out results/base_dsf_traffic_repeat --set model.head=normalizing_flow --set train.train_stratified=true --set data.input_size=14 --set 'model.dilations=[1, 7]' --set model.cross_series_hidden=0 --set train.learning_rate=0.002 --set 'features.future=[{type: weekend_indicator}, {type: saturday_proximity}, {type: dayofweek_dummies}, {type: seasonal_naive_anchor, lags: [1]}, {type: weekday_mean_anchor, windows: [1, 2, 4, 8]}, {type: weekday_mean_anchor, windows: [4], residual_window: 1}]'
```

The local follow-up script
`results/base_dsf_tuning_20261216/traffic_rolling_check.py` reproduces both Traffic
scores from the same fit and resumes from `traffic_rolling_scores.jsonl`.

## Local artifacts and checks

- `results/base_dsf_tuning_20261216/plan.json`: frozen candidate configs, data hashes,
  code hash and environment.
- `results/base_dsf_tuning_20261216/selected.json`: selected overrides and historical
  ranking.
- `results/base_dsf_tuning_20261216/runs.jsonl`: all 100 primary fits, including
  resolved configs, evaluated indices, scores and training metadata.
- `results/base_dsf_tuning_20261216/summary.csv`: all hierarchy-level comparisons.
- `results/base_dsf_tuning_20261216/historical_summary.csv`: screening and
  confirmation means by candidate.
- `results/base_dsf_tuning_20261216/per_seed_comparison.csv`: paired final scores.
- `results/base_dsf_tuning_20261216/wiki_snapshots_scores.jsonl`: secondary Wiki2 fits.
- `results/base_dsf_tuning_20261216/traffic_rolling_scores.jsonl`: five Traffic
  follow-up fits.
- `results/base_dsf_tuning_20261216/traffic_rolling_summary.csv`: all 27-origin
  Traffic hierarchy-level comparisons.
- `results/improved_base_dsf_20261216/`: cached matched baseline fits and manifest.

All primary scores are finite; the 20 final fits have complete seed sets and exactly
1,000 forecast draws. Dataset SHA-256 hashes match the previous baseline run.

Thirty applicable checks passed: the new tuning protocol tests, layering checks,
config-loading checks for the four datasets, and existing feature tests. Ruff check
and format check pass for the new Python files. A broader config test run has 12
existing failures involving stale dataset-name expectations and missing unrelated
external data directories; those files were not changed by this experiment.
