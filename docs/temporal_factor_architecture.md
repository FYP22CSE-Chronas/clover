# Coherent forecast paths with persistent shocks

**Status** Proposed architecture for the `feature/new-architecture` branch. The first experiment targets uncertainty in multi-period totals, such as the number of deaths over the next quarter. Lower error on individual dates is a separate question.

## Why change the sampler?

CLOVER already makes each geographic or grouped total equal the sum of its bottom series in every draw. Its Gaussian and deep sigmoidal flow (DSF) samplers draw both the shared factors and the series-specific noise with a fresh horizon coordinate. Conditional on one model and one input window, a surprisingly high first month therefore carries no information about the random deviation in the second month. The decoder can still learn seasonal means and horizon-specific scales. The missing quantity is the covariance between forecast errors on different dates. [Current samplers](../model/distribution.py)

Keep the existing spatial model as the starting point. On five seeds, adding DSF to Gaussian Pi-HSVP lowered mean sCRPS on labour (0.00794 to 0.00748) and US deaths (0.01939 to 0.01778), while Australian retail favored Gaussian (0.01879 vs 0.01906). These are pointwise scores. They motivate testing both heads but give no evidence about path quality. [Experiment 05](exp_05_pi_hsvp_dsf_benchmark.md)

## Forecast from one origin

```mermaid
flowchart LR
  W["Bottom histories and covariates"] --> C["CLOVER encoder, mixer and decoder"]
  C --> P["Bottom location, scale and factor loadings per step"]
  P --> D["Restore raw units and draw bottom paths"]
  F["Persistent shared factors"] --> D
  I["Persistent series-specific shocks"] --> T["Identity or existing DSF"]
  T --> D
  D --> S["Clip bottom draws, then aggregate with S"]
  S --> Y["Coherent paths at every hierarchy level"]
```

Let `H` be the horizon, `Nb` the number of bottom series, `K` the factor rank and `M` the number of paths. For one origin and one path, draw independent standard normal vectors `u[h]` of length `K` and `v[h]` of length `Nb` at every step. Initialize `f[1] = u[1]` and `z[1] = v[1]`. For later steps use

```text
f[h] = rho_f * f[h-1] + sqrt(1 - rho_f^2) * u[h]
z[h] = rho_z * z[h-1] + sqrt(1 - rho_z^2) * v[h]

b[h] = mu[h] + sigma[h] * T_h(z[h]) + F[h] @ f[h]
y[h] = S @ relu(b[h])
```

Each output path has shape `[H, N]` for `N` hierarchy rows. The batched sampler returns `[B, H, N, M]`. The path index stays aligned through the horizon and resets at every forecast origin. The existing window scaler supplies raw-unit `mu, sigma, F`. `T_h` is the identity for Gaussian or the existing per-series DSF applied only to the series-specific shock. The Pi branch and HS-VP factor refiner can supply the same parameters through their existing forward pass. [Network](../experiments/pi_hsvp_dsf/network.py) and [normalization](../model/normalization.py)

Fit two scalar parameters per model, each initialized to zero and mapped through `0.99 * tanh(theta)`. With a frozen backbone, each latent vector at a given horizon still has independent standard normal entries. Consequently the full one-step distribution across series, including its clipped aggregates, matches that of the fitted backbone at every horizon. Across dates, shared shocks contribute `rho_f^|h-j| F[h] F[j]^T` to the pre-clipping covariance. The second coefficient allows an individual series to stay unusually high even when the common factor is weak. The recurrence adds work linear in `B * M * H * (Nb + K)` and requires no space-time covariance matrix.

For example, four unit-variance Gaussian errors with lag-one correlation 0.6 have sum variance 9.472, versus 4 under independence. The same four marginal forecasts can therefore imply quite different intervals for a four-period total.

## Fitting and integration

1. Use the existing pipeline to prepare splits, fit history features on training rows, and train a Gaussian or DSF backbone. Reserve a chronological tail of the training period for fitting the two coefficients. Backbone training targets must end before that tail. Use a separate earlier development block for backbone early stopping so the coefficient-fit and validation targets remain out of the backbone fit. Recompute all data-dependent fits at the corresponding cutoffs.
2. Freeze the selected backbone and cache its denormalized parameters on the reserved origins. Fit only the two coefficients using the existing energy score on coherent samples of the complete horizon-by-series block. Fixed positive per-node scales computed from backbone training rows (mean absolute value floored at one) can put small nodes on a comparable footing. Apply the same scales to samples and targets for this score. Fresh independent Monte Carlo paths per update give the existing energy-score estimator its intended sampling scheme. [Energy score](../training/losses.py)
3. Put the sampler, fitting loop and per-origin scoring in a proposed `experiments/temporal_factors/` package. Reuse `FactorParams` or `FlowParams`, `denormalize_params`, the DSF transform, `coherent_aggregate`, and the existing window batchers. Call the same experimental sampler in coefficient fitting and forecasting. Save the two coefficients with the backbone checkpoint identity, head and fit cutoffs. The standard trainer hardcodes `sample_coherent`, so use it for the backbone and place the two-parameter fit in the experiment runner. [Trainer](../training/trainer.py) and [layer conventions](../IMPLEMENTATION.md)

## First comparison and decision

- Use labour (`H=12`), US deaths (`H=12`) and prison (`H=8`) with the repository's non-overlapping rolling validation and test origins. Record the exact cutoffs and use the same origins, seeds, checkpoints and draw counts for each paired comparison. Traffic (`H=1`) provides a one-step identity check across its 27 test windows. Its historical experiment tables used different numbers of test windows, so score those controls again. [Split implementation](../data/windows.py) and [benchmark caveat](exp_05_pi_hsvp_dsf_benchmark.md)
- For each frozen backbone compare independent draws, persistent shared factors only, persistent series shocks only, and both. Start with Gaussian CLOVER and then repeat the comparison with Pi-HSVP-DSF. The within-checkpoint comparisons isolate persistence. Factor directions can change across horizons in a frozen head, so the shared-factor-only arm tests whether carrying their coordinates forward is useful.
- Make sCRPS of the **whole-horizon sum** the primary metric. Within each origin, sum each coherent path over time and score it against the corresponding observed sum at every node. Report level scores and their equal-weight mean, as in the repository. Also report joint energy, pointwise sCRPS, and empirical coverage and width of 80% intervals for the sums. Use per-origin paths for joint metrics. Concatenating origins as in `forecast_windows` is appropriate for the original pointwise sCRPS only. [Forecasting](../pipeline/runner.py) and [metrics](../training/metrics.py)
- Choose a persistence arm per backbone using primary validation sCRPS, with independence winning ties. Report paired test differences by origin and seed, and show the number of distinct origins. Retain the independent sampler for a dataset if persistence fails to improve validation. Treat a held-out improvement in cumulative sCRPS with comparable pointwise scores as evidence for better path forecasts on that dataset.

## Acceptance checks for an implementation

With identical base noise, zero coefficients must reproduce the parent sampler, and `H=1` must give identical paths for any coefficients. Check fixed-seed reproducibility, finite gradients through both coefficients, and signed lag correlations on synthetic Gaussian paths. Verify pathwise `y == S @ clipped_bottom` to floating-point tolerance on both a tree and an overlapping grouped hierarchy. Repeat after summing paths over time. In a synthetic independence control, validation should favor coefficients close to zero across repeated runs. A small deterministic algebra check of the four-step example above is an additional sampler reference.
