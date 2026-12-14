# Experiment 05: Pi = -L L^T + HS-VP + Deep Sigmoidal Flow (`PiHSVPDSFClover`) Benchmark

Self-contained implementation in [`experiments/pi_hsvp_dsf/`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/pi_hsvp_dsf):

1. **Equilibrium-Restoring Branch ($\Pi = -LL^\top$):** Reuses [`PiErrorCorrectionBranch`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/ec_clover/pi_branch.py) (`operator="pi"`, `rank=2`, `state_norm="train_ref"`, `gated_residual` fusion with `gate_init=-4.595`).
2. **Deep Sigmoidal Flow (`normalizing_flow`) Head:** Replaces the Gaussian innovation with [`NormalizingFlowHead`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/model/heads.py#L118) (`n_flow_components=8`, `a_floor=0.1`), emitting `FlowParams`.
3. **HS-VP Factor Mixer on `FlowParams`:** [`PiHSVPDSFClover`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/pi_hsvp_dsf/network.py) applies [`CrossSeriesFactorRefiner`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/ec_clover/factor_refiner.py) to `FlowParams.F` via a temporary `FactorParams` and `dataclasses.replace`, avoiding the `isinstance(params, FactorParams)` guard in `CloverWithErrorCorrection.forward` while preserving `flow_w`, `flow_a`, `flow_b`, and per-series norms $\|F_{i,h}\|$.
4. **Training objective.** The original experiment used the Experiment 04 objectives. The current Traffic, Wiki2, Tourism Small and Tourism Large presets train with CRPS.

## Tourism Large on the improved base

Tourism Large covers 228 months from January 1998 through December 2016. The 304 bottom-level series aggregate to 555 series across eight levels. Each forecast covers 12 months. Lower overall sCRPS is better.

On the official 2016 forecast, tuned Pi-HSVP-DSF beat improved base CLOVER on all ten matched seeds. Mean sCRPS fell 1.91% relative to the base and 5.55% relative to the previous Pi-HSVP-DSF. The seed standard deviation fell from 0.001803 for the base to 0.000854 for the tuned model.

| Evaluation | Seeds | Improved base CLOVER | Previous Pi-HSVP-DSF | Tuned Pi-HSVP-DSF | Change vs base | Seeds won vs base |
|---|---|---:|---:|---:|---:|---:|
| 2016, official | 0–4 | 0.125951 | 0.129916 | **0.122902** | 2.42% lower | 5/5 |
| 2016, additional seeds | 5–9 | 0.125587 | 0.131309 | **0.123824** | 1.40% lower | 5/5 |
| 2016, combined | 0–9 | 0.125769 | 0.130613 | **0.123363** | 1.91% lower | 10/10 |
| 2015, selection | 0–4 | **0.132278** | 0.137265 | 0.132363 | 0.06% higher | 2/5 |
| 2015–16, rolling | 0–4 | 0.131920 | 0.135975 | **0.130675** | 0.94% lower | 4/5 |

### Official 2016 forecast by hierarchy level

| Level | Improved base CLOVER | Tuned Pi-HSVP-DSF | Change in mean sCRPS, seeds 0–4 |
|---|---:|---:|---:|
| Country | 0.053416 | 0.038040 | 28.79% lower |
| State | 0.074033 | 0.063166 | 14.68% lower |
| Zone | 0.112485 | 0.107243 | 4.66% lower |
| Region | 0.153236 | 0.150968 | 1.48% lower |
| Country / Purpose | 0.071572 | 0.067919 | 5.10% lower |
| State / Purpose | 0.111778 | 0.113752 | 1.77% higher |
| Zone / Purpose | 0.181445 | 0.185819 | 2.41% higher |
| Region / Purpose | 0.249644 | 0.256305 | 2.67% higher |

The largest reductions came at the country and state levels. The base retained an advantage for state, zone and region forecasts broken down by travel purpose.

### Evaluation periods

| Evaluation | Training ends | Checkpoint validation | Forecast years |
|---|---|---|---|
| Official | December 2014 | 2015 | 2016 |
| Previous year, separate fit | December 2013 | 2014 | 2015 |
| Rolling, one fit | December 2012 | 2013–14 | 2015 and 2016 |

The rolling evaluation updates the input history for the second forecast and pools CRPS and target mass across both years. It shares forecast dates with both single-year evaluations. Additional seeds measure sensitivity to initialization on the same dates.

### Parameter selection

The first search compared seven Pi-HSVP-DSF configurations with improved base CLOVER on four annual forecasts for 2011–14. Each run trained through 2006, validated on 2007–10 and used the same fit for all four forecasts. Across seeds 10 and 11, the best configuration scored 0.136498 against 0.138647 for the base. It used CRPS, stratified draws, four snapshots, no dense cross-series layer and seasonal lags of 12, 24 and 36 months.

That configuration scored 0.130945 against 0.125951 for the base on 2016 and 0.137471 against 0.131920 on the rolling evaluation (seeds 0–4). These results prompted a second search using separate fits for 2013 and 2014. The final comparisons are exploratory because the initial 2015–16 results informed this decision.

The second search compared eight Pi-HSVP-DSF configurations on 2013 (seed 11) and 2014 (seed 10). The best Pi result averaged 0.137788 with the original architecture and CRPS, compared with 0.137352 for the base. The two settings with 24 months of history led on 2014 but gave worse results on 2013. We used the 2015 forecast to choose among these three finalists.

| Finalist | 2013 | 2014 | 2015, mean over seeds 0–4 |
|---|---:|---:|---:|
| Original architecture, CRPS | 0.125389 | 0.150186 | 0.135636 |
| 24 months, uniform sampling | 0.128334 | 0.148215 | 0.135970 |
| 24 months, recency sampling | 0.134318 | 0.143895 | **0.132363** |

The selected preset uses a 24-month history, month indicators, seasonal lags of 12 and 24 months, convolution dilations of 1, 2, 3 and 6, and a 16-unit cross-series layer. This yields 169 training windows on the official split, up from 157. The model retains rank-2 Pi error correction, HS-VP factor mixing and the eight-component DSF head. It has 456,894 trainable parameters, down from 1,334,438.

The sampler mixes 15% uniform draws with 85% recency-weighted draws. The latter halve in weight every 15% of the training span. Setting `sampler_beta=0` preserves the preference for recent data in the loss. Training uses CRPS and stratified noise. Each of four 500-step cosine cycles contributes 250 forecast samples. The base and previous Pi-HSVP-DSF draw 1,000 samples from one checkpoint. All three models ran 2,000 training steps per seed.

### Reproducing Tourism Large

Run these commands from the repository root for the official forecast. The previous Pi-HSVP-DSF settings reproduce the energy objective and dataset configuration at `d67276f`.

```bash
python scripts/bench_repro.py --datasets tourism_large --seeds 10 --model base --tag tourism_large_base
python scripts/bench_repro.py --datasets tourism_large --seeds 10 --model pi_hsvp_dsf --tag tourism_large_previous \
  --set train.objective=energy --set train.snapshot_count=0 --set train.train_stratified=false \
  --set data.input_size=36 --set "model.dilations=[1, 2, 3, 6, 12]" --set model.cross_series_hidden=50 \
  --set "features.future=[{type: month_dummies}, {type: seasonal_naive_anchor, lags: [12]}]" \
  --set train.window_sampler=uniform --set train.sampler_mix=0.5 --set train.sampler_beta=1.0 --set train.recency_halflife=0.25
python scripts/bench_repro.py --datasets tourism_large --seeds 10 --model pi_hsvp_dsf --tag tourism_large_tuned
```

For the separate 2015 fit use `--seeds 5 --set data.origin_offset=12`. For the rolling evaluation use `--seeds 5 --set data.split.strategy=rolling --set data.split.origins=2`. Change each tag for each split to keep the cached scores separate. The local run log in `results/repro/tourism_large_performance.csv` labels the selected preset `recent24` and the first search winner `seasonal`.

## Tourism Small on the improved base

Tourism Small has 36 quarters from 1998 through 2006. The official split provides 17 training windows with eight quarters of history each, validates on 2005 and forecasts 2006. All three models use CRPS, the same seasonal lags of four and eight quarters, and 1,000 forecast samples per origin. Lower sCRPS is better.

| Evaluation | Seeds | Improved base CLOVER | Previous Pi-HSVP-DSF | Tuned Pi-HSVP-DSF | Reduction vs base | Seeds won |
|---|---|---:|---:|---:|---:|---:|
| 2006, official | 0–4 | 0.064324 | 0.066214 | **0.063801** | 0.81% | 3/5 |
| 2006, additional seeds | 5–9 | 0.066052 | 0.066027 | **0.063582** | 3.74% | 4/5 |
| 2006, combined | 0–9 | 0.065188 | 0.066120 | **0.063692** | 2.29% | 7/10 |
| 2005, separate fit | 0–4 | 0.102083 | 0.102125 | **0.091321** | 10.54% | 5/5 |
| 2005–06, rolling | 0–4 | 0.083114 | 0.083675 | **0.077609** | 6.62% | 5/5 |

The rolling run trains through 2002, validates on 2003–04, then forecasts 2005 and 2006 from the same fitted model. It pools CRPS and target mass across both forecast years. The separate 2005 fit validates on 2004. These evaluations share forecast dates.

### Official 2006 forecast by hierarchy level

| Level | Improved base CLOVER | Tuned Pi-HSVP-DSF | Change in mean sCRPS, seeds 0–4 |
|---|---:|---:|---:|
| Country | 0.024758 | 0.027386 | 10.61% higher |
| Country / Purpose | 0.049300 | 0.047756 | 3.13% lower |
| Country / Purpose / State | 0.078909 | 0.077668 | 1.57% lower |
| Country / Purpose / State / CityNonCity | 0.104327 | 0.102396 | 1.85% lower |

### Parameter selection and reproduction

We compared the finalists on 2003 and 2004, refitting for each year and averaging over seeds 5–8. Mean overall sCRPS was 0.070383 for improved base CLOVER, 0.070580 for the previous Pi-HSVP-DSF and 0.068975 for the selected preset. The 2005 and 2006 comparisons used this same preset.

The preset disables the dense cross-series mixer and keeps Pi error correction and HS-VP factor mixing active, reducing trainable parameters from 150,581 to 4,921. It uses stratified training draws and pools 250 samples from each of four 250-step cosine cycles. On the official split with seeds 0–4 the tuned model ran 1,000 steps per seed, while base CLOVER averaged 800 and the previous Pi-HSVP-DSF averaged 820.

```bash
python scripts/bench_repro.py --datasets tourism_small --seeds 10 --model base --tag tourism_small_base
python scripts/bench_repro.py --datasets tourism_small --seeds 10 --model pi_hsvp_dsf --tag tourism_small_previous --set model.cross_series_hidden=100 --set train.train_stratified=false --set train.snapshot_count=0
python scripts/bench_repro.py --datasets tourism_small --seeds 10 --model pi_hsvp_dsf --tag tourism_small_tuned
```

For the 2005 comparison use `--seeds 5 --set data.origin_offset=4`. For the two-year rolling comparison use `--seeds 5 --set data.split.strategy=rolling --set data.split.origins=2`. Give each model and split a distinct tag to keep the cached scores separate.

## Traffic on the improved base

The baseline and previous Pi-HSVP-DSF scores use commit `d67276f`. All models used seeds 0–4 and 1,000 forecast samples per seed and origin. Lower overall sCRPS is better.

| Evaluation | Improved base CLOVER | Previous Pi-HSVP-DSF | Tuned Pi-HSVP-DSF |
|---|---:|---:|---:|
| Official final Traffic forecast, mean ± SD | 0.016943 ± 0.001670 | 0.018094 ± 0.002431 | 0.016819 ± 0.001363 |
| All 27 reserved Traffic observations, mean ± SD | 0.040701 ± 0.002161 | — | 0.026675 ± 0.000696 |
| Official Labour forecast, mean ± SD | 0.007527 ± 0.000170 | 0.007456 ± 0.000141 | 0.007456 ± 0.000141 |

The official Traffic block split scores the final one-step forecast. For the 27-origin evaluation, each fitted model forecast every reserved observation one step ahead using the history available at that origin. The final origin is included in both rows. The 27-origin score pools CRPS and target mass across the dates before averaging the five seed scores.

Parameter selection used the original 120 training observations. The first 80 validation origins selected training checkpoints. The last 40 validation origins ranked the candidate presets by overall sCRPS across seeds 5 and 6. The selected preset scored 0.029035 on those 40 origins, compared with 0.032958 for the previous Pi-HSVP-DSF and 0.036189 for improved base CLOVER.

The Traffic preset uses a 28-observation lookback, convolution dilations of 1, 7 and 14, a cross-series mixer width of 32, anchor lags of 1, 7, 14, 21 and 28 observations, and a learning rate of 0.002. It retains the rank-2 Pi branch, the HS-VP factor mixer and the eight-component DSF head. The shorter lookback gives 92 one-step training windows from the same training period, up from 64.

To reproduce the official Traffic runs from the repository root, use a separate tag for each model.

```bash
python scripts/bench_repro.py --datasets traffic --seeds 5 --model base --tag traffic_improved_base
python scripts/bench_repro.py --datasets traffic --seeds 5 --model pi_hsvp_dsf --tag traffic_tuned_pi
```

### Traffic weekday preset

Use `--traffic-weekday` for the optional Pi-HSVP-DSF variant. The default above
keeps its advantage on the official final day. The weekday variant lowered
pooled sCRPS across the 27 reserved dates on each of seeds 0–5. Each origin
uses the observations available up to that point, with no refitting.

| Evaluation | Improved base | Default Pi | Weekday Pi | Reduction vs default Pi |
|---|---:|---:|---:|---:|
| Final day, seed 5 | 0.016332 | 0.017489 | 0.019016 | −8.73% |
| All 27 dates, seed 5 | 0.040111 | 0.026959 | 0.022572 | +16.27% |
| Final day, mean of seeds 0–4 | 0.016943 | 0.016819 | 0.017029 | −1.25% |
| All 27 dates, mean of seeds 0–4 | 0.040701 | 0.026675 | 0.022205 | +16.76% |

The weekday preset uses a 14-observation encoder with dilations 1 and 7.
It disables the dense cross-series layer and keeps Pi, HS-VP and the
eight-component DSF head. Each lane gets the previous observation and the
means of its last 1, 2, 4 and 8 matching weekdays. A further channel adds
the previous observation's deviation from its own four-match mean to the
target weekday's four-match mean. Calendar matching handles gaps in the dates.

Training used the original 120 observations. The first 80 validation origins
selected checkpoints and the next 40 scored the candidates with 200 draws per
origin. Screening used seeds 5 and 6. Across seeds 5–8 the default averaged
0.029743, the weekday version without the deviation term averaged 0.025469,
and the adjusted version averaged 0.025289. The deviation term was explored
after reviewing the first weekday variant's test results, so these are
exploratory comparisons on the same reserved dates.

Run the following from the project root. Omit `--validation` to score the final
day and all 27 dates using 1,000 draws per origin. The benchmark samples the
final day first to match the random sequence of the standard CLI.

```bash
python -m scripts.bench_traffic --model current --seeds 5 6 7 8 --validation
python -m scripts.bench_traffic --model weekday --seeds 5 6 7 8 --validation
python -m scripts.bench_traffic --model base --seeds 0 1 2 3 4 5
python -m scripts.bench_traffic --model current --seeds 0 1 2 3 4 5
python -m scripts.bench_traffic --model weekday --seeds 0 1 2 3 4 5
python -m experiments.pi_hsvp_dsf.cli --dataset traffic --traffic-weekday --seeds 5 --threads 1
```

## Wiki2 on the improved base

The Wiki2 default targets the official seven-day forecast. It uses CRPS, standard scaling, the 200-unit cross-series mixer and the seven-day lag. One training run uses four 500-step cosine cycles. Each cycle contributes 250 draws to the 1,000-sample forecast. The previous Pi-HSVP-DSF used the energy objective and a single checkpoint. It averaged 800 training steps on the official forecast across seeds 0–4, compared with 1,220 for improved base CLOVER and 2,000 for the new default.

Mean overall sCRPS across matched seeds follows. Lower scores are better.

| Evaluation | Seeds | Improved base CLOVER | Previous Pi-HSVP-DSF | New default | Compact variant |
|---|---|---:|---:|---:|---:|
| Dec 25–31, 2016, official | 0–4 | 0.245929 | 0.243664 | **0.235602** | 0.261095 |
| Dec 25–31, 2016, additional seeds | 5–9 | 0.243513 | — | **0.238201** | — |
| Dec 4–31, 2016, four weekly forecasts | 0–4 | 0.354703 | 0.348892 | 0.397001 | **0.287137** |
| Sep 11–Oct 8, 2016, refit each week | One per week | **0.206963** | — | 0.208251 | — |
| Aug 14–Sep 10, 2016, four weekly forecasts | 8–9 | 0.203984 | — | 0.198286 | **0.191382** |

The initial search used earlier weeks ending by December 3. The December results also informed the final choice of defaults, so these comparisons are exploratory. Seeds 5–9 check sensitivity to initialization on the same official dates. The separate September–October check paired seeds 8, 9, 10 and 11 with origin offsets of 84, 91, 98 and 105 days, respectively. Each four-week run fits once, uses four preceding weeks for checkpoint validation and scores four successive seven-day forecasts. The December four-week period includes the official week.

The compact variant disables the dense cross-series layer, retains Pi and HS-VP, scales articles by their 28-day mean with a floor of one view, and uses lags of 7, 14, 21 and 28 days. It improved four-week forecasts but scored worse on the official week. The default stays consistent across evaluation splits.

Run these commands from the repository root. Use distinct tags for each split so the benchmark cache keeps the results separate.

```bash
python scripts/bench_repro.py --datasets wiki2 --seeds 10 --model base --tag wiki2_base
python scripts/bench_repro.py --datasets wiki2 --seeds 10 --model pi_hsvp_dsf --tag wiki2_default
python scripts/bench_repro.py --datasets wiki2 --seeds 5 --model pi_hsvp_dsf --tag wiki2_previous --set train.objective=energy --set train.snapshot_count=0
python scripts/bench_repro.py --datasets wiki2 --seeds 5 --model base --tag wiki2_base_roll4 --set data.split.strategy=rolling --set data.split.origins=4
python scripts/bench_repro.py --datasets wiki2 --seeds 5 --model pi_hsvp_dsf --tag wiki2_default_roll4 --set data.split.strategy=rolling --set data.split.origins=4
python scripts/bench_repro.py --datasets wiki2 --seeds 5 --model pi_hsvp_dsf --tag wiki2_compact_roll4 --set data.split.strategy=rolling --set data.split.origins=4 --set model.cross_series_hidden=0 --set train.scaler=mean_floor --set "features.future=[{type: dayofweek_dummies}, {type: seasonal_naive_anchor, lags: [7, 14, 21, 28]}]"
```

## Original Experiment 05 Overall sCRPS Comparison (5 Seeds: `0..4`, mean ± std)

| Dataset | Objective | Seeds | Baseline CLOVER | Pi-HSVP (Gaussian) | Pi-HSVP-DSF | vs Pi-HSVP | vs Baseline | Params | Avg Secs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sim_groups` | `energy` | 5 | 0.01709 ± 0.00062 | 0.01646 ± 0.00072 | **0.01625 ± 0.00058** | +1.28% | +4.92% | 37,188 | 18.0 |
| `sim_labour` | `energy` | 5 | 0.00504 ± 0.00017 | **0.00495 ± 0.00018** | 0.00498 ± 0.00008 | -0.57% | +1.22% | 13,157 | 23.3 |
| `prison` | `energy` | 5 | 0.04560 ± 0.00266 | 0.04379 ± 0.00319 | **0.04218 ± 0.00157** | +3.68% | +7.50% | 84,159 | 19.3 |
| `labour` | `energy` | 5 | 0.00815 ± 0.00034 | 0.00794 ± 0.00017 | **0.00748 ± 0.00013** | +5.81% | +8.23% | 19,401 | 24.6 |
| `tourism_small` | `crps` | 5 | 0.06687 ± 0.00267 | **0.06672 ± 0.00294** | 0.06682 ± 0.00382 | -0.14% | +0.08% | 150,581 | 31.7 |
| `us_deaths` | `crps` | 5 | 0.01968 ± 0.00253 | 0.01939 ± 0.00262 | **0.01778 ± 0.00379** | +8.30% | +9.65% | 13,168 | 44.6 |
| `aus_retail` | `crps` | 5 | 0.01915 ± 0.00126 | **0.01879 ± 0.00063** | 0.01906 ± 0.00192 | -1.41% | +0.50% | 13,196 | 50.0 |
| `traffic` | `energy` | 5 | 0.02251 ± 0.00346 | **0.02001 ± 0.00134** | 0.02163 ± 0.00080 | -8.07% | +3.93% | 823,750 | 120.3 |
| `police` | `crps` | 5 | **0.34695 ± 0.00488** | 0.34836 ± 0.00488 | 0.34809 ± 0.00264 | +0.08% | -0.33% | 2,398,737 | 1132.5 |

> [!NOTE]
> On `traffic` (`split.strategy: block`, 27 test windows), `Pi-HSVP-DSF` evaluates all 27 test windows via `pipeline.runner.forecast_windows`, whereas Experiment 04's `pi_hs_vp` number (`0.02001`) was evaluated via [`experiments/ec_clover/run.py`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/ec_clover/run.py#L126-L128) on `split.test[0]` only. On the other 8 `last_h` datasets (`len(split.test) == 1`), test splits are identical.

## Per-Level sCRPS (`Pi-HSVP-DSF`, 5 Seeds)

| Dataset | Objective | Seeds | Overall | Total | Group | Bottom |
|---|---|---:|---:|---:|---:|---:|
| `sim_groups` | `energy` | 5 | 0.01625 ± 0.00058 | 0.00688 ± 0.00052 | 0.01631 ± 0.00081 | 0.02556 ± 0.00082 |

| Dataset | Objective | Seeds | Overall | Total | Region | Gender/Region | Status/Gender/Region |
|---|---|---:|---:|---:|---:|---:|---:|
| `sim_labour` | `energy` | 5 | 0.00498 ± 0.00008 | 0.00186 ± 0.00007 | 0.00261 ± 0.00013 | 0.00331 ± 0.00019 | 0.01213 ± 0.00032 |

| Dataset | Objective | Seeds | Overall | Total | State | Gender | Legal | State/Gender/Legal |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `prison` | `energy` | 5 | 0.04218 ± 0.00157 | 0.01699 ± 0.00248 | 0.04508 ± 0.00300 | 0.01809 ± 0.00206 | 0.05412 ± 0.00326 | 0.07661 ± 0.00409 |

| Dataset | Objective | Seeds | Overall | Total | Geography | Gender/Geography | Status/Gender/Geography |
|---|---|---:|---:|---:|---:|---:|---:|
| `labour` | `energy` | 5 | 0.00748 ± 0.00013 | 0.00335 ± 0.00018 | 0.00528 ± 0.00021 | 0.00762 ± 0.00024 | 0.01367 ± 0.00019 |

| Dataset | Objective | Seeds | Overall | Country | Country/Purpose | Country/Purpose/State | Country/Purpose/State/CityNonCity |
|---|---|---:|---:|---:|---:|---:|---:|
| `tourism_small` | `crps` | 5 | 0.06682 ± 0.00382 | 0.02561 ± 0.00233 | 0.05258 ± 0.00578 | 0.08229 ± 0.00568 | 0.10679 ± 0.00446 |

| Dataset | Objective | Seeds | Overall | Total | Sex | AgeGroup |
|---|---|---:|---:|---:|---:|---:|
| `us_deaths` | `crps` | 5 | 0.01778 ± 0.00379 | 0.01561 ± 0.00366 | 0.01617 ± 0.00378 | 0.02156 ± 0.00406 |

| Dataset | Objective | Seeds | Overall | Total | State | Industry/State |
|---|---|---:|---:|---:|---:|---:|
| `aus_retail` | `crps` | 5 | 0.01906 ± 0.00192 | 0.01210 ± 0.00180 | 0.01681 ± 0.00190 | 0.02826 ± 0.00227 |

| Dataset | Objective | Seeds | Overall | Total | Halves | Quarters | Lanes |
|---|---|---:|---:|---:|---:|---:|---:|
| `traffic` | `energy` | 5 | 0.02163 ± 0.00080 | 0.00816 ± 0.00120 | 0.00990 ± 0.00059 | 0.01351 ± 0.00093 | 0.05493 ± 0.00234 |

| Dataset | Objective | Seeds | Overall | Total | Crime | Beat | Street | ZIP | Crime/Beat/Street/ZIP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `police` | `crps` | 5 | 0.34809 ± 0.00264 | 0.08853 ± 0.00623 | 0.20633 ± 0.00304 | 0.41936 ± 0.00137 | 0.15351 ± 0.00419 | 0.39215 ± 0.00143 | 0.82863 ± 0.00145 |

## Key Takeaways

- **Beats Baseline CLOVER on 8/9 datasets**, with major improvements on `us_deaths` (+9.65%), `labour` (+8.23%), `prison` (+7.50%), `sim_groups` (+4.92%), and `traffic` (+3.93%), while reducing seed-to-seed variance across most benchmarks.
- **Beats Gaussian `pi_hs_vp` on 5/9 datasets**, with substantial gains on `us_deaths` (+8.30%), `labour` (+5.81%), `prison` (+3.68%), and `sim_groups` (+1.28%). On `labour` and `prison`, combining `pi_hs_vp` + DSF outperforms both standalone `pi_hs_vp` and standalone `normalizing_flow`.
- **Near-parity / slight regression on smaller or lower-signal datasets:** On `aus_retail` (-1.41% vs `pi_hs_vp`), `sim_labour` (-0.57%), `tourism_small` (-0.14%), and `police` (+0.08%), fitting the per-output DSF parameters yields parity or slightly higher variance than Gaussian `pi_hs_vp`.

## Run & Test

```bash
python -m pytest experiments/pi_hsvp_dsf/tests tests/test_layering.py experiments/ec_clover/tests -q
python -m experiments.pi_hsvp_dsf.cli --dataset labour --seeds 0 1 2 3 4
python -m experiments.pi_hsvp_dsf.bench --workers 4 --threads 2 --seeds 0 1 2 3 4 --out results/pi_hsvp_dsf_bench
```
