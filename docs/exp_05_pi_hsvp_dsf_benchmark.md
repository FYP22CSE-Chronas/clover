# Experiment 05: Pi = -L L^T + HS-VP + Deep Sigmoidal Flow (`PiHSVPDSFClover`) Benchmark

Self-contained implementation in [`experiments/pi_hsvp_dsf/`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/pi_hsvp_dsf):

1. **Equilibrium-Restoring Branch ($\Pi = -LL^\top$):** Reuses [`PiErrorCorrectionBranch`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/ec_clover/pi_branch.py) (`operator="pi"`, `rank=2`, `state_norm="train_ref"`, `gated_residual` fusion with `gate_init=-4.595`).
2. **Deep Sigmoidal Flow (`normalizing_flow`) Head:** Replaces the Gaussian innovation with [`NormalizingFlowHead`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/model/heads.py#L118) (`n_flow_components=8`, `a_floor=0.1`), emitting `FlowParams`.
3. **HS-VP Factor Mixer on `FlowParams`:** [`PiHSVPDSFClover`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/pi_hsvp_dsf/network.py) applies [`CrossSeriesFactorRefiner`](file:///d:/FYP%20-%20Hierarchical%20Time%20Series/CLOVER/experiments/ec_clover/factor_refiner.py) to `FlowParams.F` via a temporary `FactorParams` and `dataclasses.replace`, avoiding the `isinstance(params, FactorParams)` guard in `CloverWithErrorCorrection.forward` while preserving `flow_w`, `flow_a`, `flow_b`, and per-series norms $\|F_{i,h}\|$.
4. **Dataset-Appropriate Objectives:** Matches Experiment 04's objective selection (`energy` on longer/dense datasets, `crps` on short or scale-heterogeneous datasets).

## Overall sCRPS Comparison (5 Seeds: `0..4`, mean ± std)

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
