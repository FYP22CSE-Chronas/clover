# Prison and Police: Gaussian base versus DSF

This experiment compares the current improved Gaussian CLOVER base with the same
base using `model.head=normalizing_flow`, over matched seeds 0–4. Dataset features,
training settings, splits and evaluation budgets are identical between heads.
Each forecast uses 1,000 stratified draws. Lower overall sCRPS is better.

## Results

| Dataset | Gaussian base, mean ± std | DSF, mean ± std | Reduction | Seeds won |
|---|---:|---:|---:|---:|
| Prison | 0.045467 ± 0.002125 | 0.043942 ± 0.001879 | 3.35% | 4/5 |
| Police | 0.346743 ± 0.003049 | 0.348360 ± 0.003617 | −0.47% | 1/5 |

Standard deviations use `ddof=0`. Positive reduction means DSF improves; Police's
negative reduction means its score worsens by 0.47%. DSF improves the Prison
benchmark, while the Gaussian base performs better on Police in this five-seed
comparison. All 20 fits are complete.

Prison improves at Total, State and Gender, while Legal and the bottom level
slightly worsen:

| Prison level | Gaussian base | DSF |
|---|---:|---:|
| Total | 0.026126 | 0.021556 |
| State | 0.050660 | 0.050042 |
| Gender | 0.026539 | 0.022268 |
| Legal | 0.050869 | 0.051033 |
| State/Gender/Legal | 0.073142 | 0.074813 |

Police's small bottom-level improvement is outweighed by worse aggregate scores:

| Police level | Gaussian base | DSF | DSF change |
|---|---:|---:|---:|
| Total | 0.084051 | 0.089680 | 6.70% higher |
| Crime | 0.204472 | 0.206629 | 1.06% higher |
| Beat | 0.419851 | 0.420124 | 0.07% higher |
| Street | 0.150516 | 0.153071 | 1.70% higher |
| ZIP | 0.392568 | 0.392598 | 0.01% higher |
| Crime/Beat/Street/ZIP | 0.828998 | 0.828055 | 0.11% lower |

## Protocol

| Dataset | Bottom / all series | Horizon | Validation | Test |
|---|---:|---|---|---|
| Prison | 32 / 45 | 8 quarters | 2013–2014 | 2015–2016 |
| Police | 500 / 676 | 30 daily observations | October 2–31, 2021 | November 1–30, 2021 |

Prison has 17 training windows and a maximum of 1,000 training steps. Police has
189 windows and a maximum of 2,000 steps. Both retain validation-based early
stopping and checkpoint selection, so actual steps can differ between heads and
seeds. CRPS remains the training objective. This is a direct head comparison using
dataset defaults, without a hyperparameter search or Pi/HSVP components.

The Gaussian and DSF models have 81,766 and 83,470 parameters on Prison, and
2,394,474 and 2,396,946 on Police. Prison uses one PyTorch thread per worker;
both Police heads use two. Preliminary one-thread Police runs were archived and
are excluded from the reported comparison. CPU worker counts control memory use.

After the first completed Police DSF seed, inference was computed in sample blocks
of 128 to bound temporary memory and permit two workers. A check at the full
Police transform shape `[1, 30, 500, 1000]` produced bitwise-identical results.
Validation samples and generator states also matched exactly for both iid and
stratified draws. The block operation introduces no random draws and leaves
gradient-enabled training unchanged. The forecast budget remains 1,000 samples.

## Reproduction

Use a fresh output directory because the existing benchmark appends records and
does not automatically skip completed jobs.

```powershell
New-Item -ItemType Directory -Path results/prison_police_repeat -ErrorAction Stop | Out-Null
python scripts/bench_flow_vs_gaussian.py --datasets prison --seeds 5 --workers 2 --threads 1 --jsonl results/prison_police_repeat/prison.jsonl --out results/prison_police_repeat/prison_summary.json
python scripts/bench_flow_vs_gaussian.py --datasets police --seeds 5 --workers 1 --threads 2 --jsonl results/prison_police_repeat/police.jsonl --out results/prison_police_repeat/police_summary.json
```

## Local artifacts

Study files are in `results/prison_police_base_dsf_20261216/`:

- `manifest.json`: resolved configs for both heads, source and dataset hashes,
  seeds, dates, parameter counts and CPU settings.
- `prison_scores.jsonl`, `prison_summary.json`: complete Prison comparison.
- `police_gaussian_scores.jsonl`, `police_dsf_scores.jsonl`: reported Police fits.
- `comparison.csv`, `comparison.json`: combined overall and per-level comparisons.
- `per_seed_comparison.csv`: paired scores and training steps for each seed/level.
- `report.md`: concise combined results.
- `validation_notes.json`: completed-fit and integrity checks.
- `police_threads1_archive/`: excluded preliminary Police runs.
- `resume_police_dsf.py`: resumable Police DSF runner with the checked inference
  buffer optimization; skips completed seeds in `police_dsf_scores.jsonl`.

The configuration check confirms that the only model/config difference between
the two heads is `model.head`. All 20 results have finite validation/test scores,
complete matched seed sets and the expected parameter counts. Dataset and source
hashes match the recorded inputs. Archived preliminary runs are excluded.

These results compare seed variation on one held-out period per dataset. They do
not establish whether the head differences persist on other forecast periods.
