# DSF comparisons over 12 seeds

All seven datasets are complete for matched seeds 0-11. The study contains
168 fits: 70 verified final fits reused from the five-seed studies and 98 new
fits for seeds 5-11. Settings selected in the earlier studies were frozen;
no tuning or selection was repeated for this extension.

Wiki2, Traffic, Labour, Tourism Small and Tourism Large compare the improved
base with default DSF against its previously selected tuned DSF configuration.
Prison and Police compare the improved Gaussian base against the same base
with the DSF head, without tuning. These are separate comparisons, not a
12-seed rerun of the original CLOVER model.

Lower overall sCRPS is better. Values below are mean +/- population standard
deviation; positive reduction means improvement. A seed win means the after
score is strictly lower than the matched before score.

| Dataset / evaluation | Before | After | Reduction | Seeds won |
|---|---:|---:|---:|---:|
| Wiki2 | 0.243445 +/- 0.006057 | 0.239202 +/- 0.004542 | +1.74% | 8/12 |
| Traffic / final day | 0.017732 +/- 0.002148 | 0.018138 +/- 0.001343 | -2.29% | 5/12 |
| Traffic / 27 origins | 0.040222 +/- 0.002192 | 0.022363 +/- 0.000367 | +44.40% | 12/12 |
| Labour | 0.007647 +/- 0.000250 | 0.007282 +/- 0.000065 | +4.77% | 11/12 |
| Tourism Small | 0.065242 +/- 0.002901 | 0.063732 +/- 0.000722 | +2.31% | 8/12 |
| Tourism Large | 0.122810 +/- 0.001099 | 0.121175 +/- 0.000645 | +1.33% | 11/12 |
| Prison | 0.046638 +/- 0.002704 | 0.043393 +/- 0.002021 | +6.96% | 10/12 |
| Police | 0.346103 +/- 0.002981 | 0.347380 +/- 0.003323 | -0.37% | 3/12 |

Traffic's two rows use the same fitted models. Forecasts evaluate the official
final day first, followed by the other 26 reserved test origins. Keeping that
order preserves the official forecast's random draws. The two rows describe
different test windows and should be interpreted separately.

Each new fit uses 1,000 forecast samples. Police uses two PyTorch CPU threads;
all other datasets use one, matching the five-seed studies. Large DSF inference
tensors are processed in sample blocks without changing training. Focused
checks established bitwise equivalence and unchanged random-number state for
the blocked transformation, including full-size Police and Tourism Large cases.

Final validation passed: all 168 identities are unique and complete; all 70
cached records exactly match their source studies; frozen configurations and
source, runner and data hashes match; parameter counts, threads and forecast
budgets match; all scores are finite. Summary statistics, wins and exports were
independently recomputed across 48 level/evaluation rows and 576 paired seed
rows. There are no failed, pending or active jobs.

Artifacts are in [results/dsf_12seeds_20261216](../results/dsf_12seeds_20261216):
[report](../results/dsf_12seeds_20261216/report.md),
[summary CSV](../results/dsf_12seeds_20261216/summary.csv),
[per-seed CSV](../results/dsf_12seeds_20261216/per_seed.csv),
[frozen plan](../results/dsf_12seeds_20261216/plan.json), and
[validation](../results/dsf_12seeds_20261216/validation.json).
The runner is [scripts/extend_dsf_seeds.py](../scripts/extend_dsf_seeds.py).
