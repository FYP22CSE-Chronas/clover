# Improved Gaussian base versus Copula-Spline

The comparison is complete for seven datasets and matched seeds 0-11. There
are 168 fit records: 144 new fits and 24 verified Gaussian Prison/Police fits
reused from the completed 12-seed study. No experiment processes remain running.

Each pair uses the current improved dataset preset, changing only
`model.head=factor_model` to `model.head=copula_spline`. Features, architecture
outside the head, scaling, splits, training settings, checkpoint selection and
evaluation budgets match. The previously selected DSF tuning overrides are
excluded from this head-only comparison. No Copula-Spline tuning was performed.

## Overall results

Lower sCRPS is better. Entries are mean +/- population standard deviation.
Positive reduction means Copula-Spline improves on the Gaussian base. Wins
count strictly lower scores on matched seeds.

| Dataset / evaluation | New Gaussian base | New base + Copula-Spline | Reduction | Wins |
|---|---:|---:|---:|---:|
| Wiki2 | 0.247909 +/- 0.008950 | 0.243653 +/- 0.007329 | +1.72% | 8/12 |
| Traffic / final day | 0.018270 +/- 0.001470 | 0.019632 +/- 0.003013 | -7.46% | 4/12 |
| Traffic / 27 origins | 0.040311 +/- 0.001829 | 0.039612 +/- 0.002584 | +1.73% | 7/12 |
| Labour | 0.007658 +/- 0.000328 | 0.007821 +/- 0.000147 | -2.12% | 3/12 |
| Tourism Small | 0.068861 +/- 0.003750 | 0.069110 +/- 0.002304 | -0.36% | 4/12 |
| Tourism Large | 0.124081 +/- 0.001002 | 0.122141 +/- 0.000995 | +1.56% | 11/12 |
| Prison | 0.046638 +/- 0.002704 | 0.047580 +/- 0.004048 | -2.02% | 6/12 |
| Police | 0.346103 +/- 0.002981 | 0.347514 +/- 0.003836 | -0.41% | 5/12 |

Copula-Spline improves mean overall sCRPS on Wiki2 and Tourism Large. Traffic's
result depends on the evaluation window: it improves across 27 reserved
origins and worsens on the official final day. The Gaussian base has the lower
mean on Labour, Tourism Small, Prison and Police. These are overall scores;
the per-level results are available in the summary CSV.

Both Traffic rows use the same fitted models. The official final day is
evaluated first, preserving its random-number sequence, followed by the other
26 reserved test origins. Test origins are excluded from fitting and validation.

## Integration and validation

The existing Copula-Spline head now supports `stratified=True` through
`sample_copula_spline_factor_model` and `sample_coherent`, using the same Latin
hypercube Gaussian coordinates as the Gaussian and DSF samplers. Default IID
samples remain bitwise identical to the original algorithm. All forecasts use
1,000 stratified draws. Police uses two PyTorch CPU threads; other datasets
use one, matching the reused Gaussian study.

The experiment runner blocks large deterministic spline inference inputs along
the sample axis to limit memory. Gradient-enabled training retains the original
transformation. Full-size Tourism Large and Police checks confirmed bitwise
equivalence. Sampling, random-state preservation, rank ordering, coherence,
gradients, end-to-end training and configuration guards passed the 12 focused
integration tests. The initial distribution, normalization and smoke run passed
71 tests, overlapping with those focused checks. Ruff and whitespace checks passed.

The final independent validation passed for all 168 unique fit identities,
frozen source/data/configuration hashes, model sizes, sample budgets, threads,
finite scores and exact preservation of the 24 cached Gaussian records.
Means, population standard deviations, percentage reductions and wins were
recomputed across 48 level/evaluation rows and 576 paired seed rows. CSV and
JSONL exports match the atomic records. There are no failed, pending or active jobs.

Artifacts: [full report](../results/base_copula_spline_12seeds_20261216/report.md),
[summary CSV](../results/base_copula_spline_12seeds_20261216/summary.csv),
[per-seed CSV](../results/base_copula_spline_12seeds_20261216/per_seed.csv),
[frozen plan](../results/base_copula_spline_12seeds_20261216/plan.json),
[validation](../results/base_copula_spline_12seeds_20261216/validation.json), and
[run/resume instructions](../results/base_copula_spline_12seeds_20261216/README.md).

Code: [sampler integration](../model/distribution.py),
[comparison runner](../scripts/compare_base_copula_spline.py), and
[focused tests](../tests/test_copula_spline_sampling.py).
