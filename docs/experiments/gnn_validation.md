# GNN validation: protocol and decision record

Written before the stage-1 runs. Results are appended below as each stage finishes,
and never edited to fit them.

## Question

Does `cross_series_gnn` (two GraphSAGE layers over the S graph, with scale features)
forecast better than CLOVER's `cross_series_mlp`, under a protocol in which no
architecture choice sees a reported test window?

## Why a new protocol

- The GNN's current design (scale features, width) was partly chosen on test
  windows, the same windows the rolling-origin backtest reported. Those results are
  preliminary.
- Five of the six datasets have exactly one validation window per fit (`last_h`).
- Under `last_h`, the validation window of origin `o` is the test window of origin
  `o + h`. So pooling validation scores across rolling origins would select on
  reported test targets.

## Windows

`data.origin_offset = o` drops the final `o` rows and refits, so train, validation and
test all move back together.

| Dataset | Arms | Eval origins (reported) | Dev origins (selection only) |
|---|---|---|---|
| labour | off, mlp100, gnn100 | 0, 12, 24, 36 | 48, 60, 72 |
| traffic | mlp, gnn | 0, 7, 14, 21 | 28, 35, 42 |
| tourism_small | mlp, gnn | 0, 4, 8 | none (too short) |
| wiki2 | mlp, gnn | 0, 7, 14, 21 | 28, 35, 42 |
| prison | mlp, gnn | 0, 8 | none (too short) |
| tourism_large | mlp, gnn | 0, 12, 24, 36 | 48, 60 |

- Every dev window, validation and test alike, ends before the earliest eval test
  window. `scripts/bench_arch.py` asserts this layout.
- Dev scores are used only to choose architectures. They are never reported as
  evidence for a choice.
- prison and tourism_small have no dev origins. They take whatever design is chosen
  on the others, unchanged, and are fully held out.
- `labour`'s paper config disables the mixer (`cross_series_hidden: 0`), which
  disables the GNN too. Its arms are `off` (the paper config) and both mixers at
  width 100.
- Every arm uses the dataset's config otherwise: the same split, seeds, training
  schedule, early stopping on the fit's own validation window, and 1000-sample,
  1%-grid sCRPS.

## Stage 1: re-validate the committed GNN

- **Arms:** `mlp` vs `gnn` exactly as committed (`gnn100` vs `mlp100` vs `off` on
  labour). No new choices are made, so stage 1 needs no selection. Its dev runs are
  the baseline for stage 3.
- **Datasets:** labour, traffic, tourism_small, wiki2. prison and tourism_large
  follow.
- **Seeds:** 0–4 at every origin, eval and dev.

## Statistics (eval origins only)

- Per dataset: paired Wilcoxon signed-rank, `gnn` vs `mlp`, over (origin, seed) cells
  (n = 15–20). Holm-corrected across datasets, separately for each metric.
- Δ% = mean(gnn) / mean(mlp) − 1, with a 95% bootstrap CI that resamples origins,
  then seeds within an origin.
- Metrics:
  - Primary: Overall sCRPS.
  - Secondary: Top (first level), Intermediate (pooled middle levels) and Bottom
    (last level).
  - Diagnostic: relative bias, 80/95% coverage, spread ratio, dependence ratio.
- Also reported: hierarchical coherence error, parameter counts (total, mixer,
  encoder), train and inference seconds, and mean ± sd across seeds.
- Timings come from 11 concurrent single-thread workers, so they are comparable
  only within one run.

## Decision rules

1. The GNN *improves* on a dataset only if Overall Δ% < 0 with a Holm-adjusted
   p < 0.05.
2. Any later GNN variant is chosen by its mean rank of dev Overall sCRPS across the
   dev datasets. It must also not be worse than the stage-1 GNN at the Top level on
   dev.
3. A default change to CLOVER needs rule 1 to hold on a majority of datasets, with no
   significant loss on any.

## Known limitations

- The eval windows are the windows the earlier backtest already reported. Fresh
  windows do not exist for these datasets. The safeguard is that no further choice
  is made on them.
- traffic's test window is a single day (`h = 1`), so each traffic test cell is very
  noisy.
- With n = 4 datasets, a cross-dataset Wilcoxon cannot reach p < 0.05: the minimum
  two-sided p is 0.125. Cross-dataset claims rest on per-dataset tests.

## Results

### Stage 1: committed GNN vs MLP, eval origins (2026-12-01)

- **Runs:** 275 runs (170 eval, 105 dev), 5 seeds, no failed jobs.
- **Full tables:** `results/stage1_eval.md`; dev, selection only:
  `results/stage1_dev.md`.
- **Reproduce:** `python scripts/bench_arch.py --datasets labour traffic
  tourism_small wiki2`, then `python scripts/arch_analysis.py`.

Overall sCRPS, paired over (origin, seed) cells, GNN vs MLP. On labour the
comparison is gnn100 vs mlp100.

| Dataset | Δ% [95% CI] | Wins | p (Holm) | Top Δ% | Bottom Δ% (p Holm) |
|---|---|---|---|---|---|
| labour | −0.4 [−8.6, +8.8] | 10/20 | 0.985 | +13.4 | −3.1 (0.048) |
| tourism_small | −6.8 [−14.1, +3.4] | 11/15 | 0.144 | −11.2 | −6.3 (0.006) |
| traffic | **+44.3** [+11.7, +90.7] | 4/20 | **0.033** | +118.1 | +16.0 (0.027) |
| wiki2 | −20.7 [−48.3, +7.7] | 11/20 | 0.144 | −16.9 | **−20.9 (<0.001, 20/20)** |

**Decision under rule 1:**
- The GNN improves Overall sCRPS on no dataset.
- It is significantly worse on traffic.
- **The default stays `cross_series_mlp`.**

**Bottom level:** the GNN is significantly better on wiki2, tourism_small and
labour.

**Observations, for stage 2. These are not decisions.**

- **traffic is one failure mode.** GNN seed 3 fails at every traffic origin, eval
  and dev alike. Its best *validation* sCRPS is about 0.096 against about 0.036 for
  every other run, so the failure is visible without test data. Excluding that seed,
  as a sensitivity check only, gives Overall +4.7% [−1.8, +12.8], p = 0.105. The
  confirmatory result above keeps the seed.
  - Training stability at traffic's learning rate (5e-3) is therefore a real GNN
    weakness.
  - A validation-based guard, such as restarts chosen by validation score, is a
    legitimate stage-3 candidate.
- **The top-level deficit is not general.** Under this protocol the GNN is *better*
  at the Top on wiki2 and tourism_small. Its top-level losses are on labour (+13%,
  not significant) and traffic.
  - The earlier "worse at the top" pattern came from the official single window.
- **On wiki2 the two mixers err in opposite directions.**
  - Relative bias is +0.124 for the MLP and −0.114 for the GNN.
  - The GNN's Top 95% coverage is 0.66, with a spread ratio of 1.94, so its
    intervals are too narrow at the aggregate.
- **Labour:** with the mixer off, CLOVER beats both mixers on eval Overall: MLP +9.4%
  (p = 0.006) and GNN +9.0% (p = 0.033). This confirms the paper config.
- **Cost:**
  - The GNN has 2–6% of the MLP's parameters (13k vs 821k on traffic).
  - Time per step is about the same, because the small datasets are dominated by
    sampling.
  - The GNN trains longer before early stopping (wiki2: 1430 vs 895 steps).
- **Coherence:** the error is ≤ 1e-6 relative for every run, which is float32
  precision; the model is coherent by construction.

### Stage 1b: tourism_large (2026-12-02)

40 eval runs, 5 seeds. tourism_large is held out from every choice. Holm is now
taken across all five datasets; the full tables are in `results/stage1_eval.md`.

| Level | MLP | GNN | Δ% [95% CI] | GNN better in | p |
|---|---|---|---|---|---|
| Overall | 0.1371 | 0.1381 | +0.7 [−1.3, +2.5] | 7/20 | 0.330 (Holm 0.660) |
| Top (Country) | 0.0565 | 0.0549 | −2.7 [−10.7, +5.3] | 13/20 | 0.388 |
| Bottom | 0.2678 | 0.2716 | **+1.4 [+0.9, +1.9]** | 2/20 | <0.001 |

- At origin 0 the MLP scores 0.1285. That matches the paper benchmark's Gaussian
  CLOVER (0.1284, 12 seeds).
- **Overall is a tie.** The GNN's bottom-level advantage seen on wiki2 and
  tourism_small reverses here: it is slightly but consistently worse at the bottom.
- The GNN mixer has 6.4k parameters against the MLP's 1.30M, and trains about 13%
  faster per step.

**Five-dataset decision, unchanged:** the GNN improves Overall significantly
nowhere and is worse on traffic (Holm p = 0.042). The default stays
`cross_series_mlp`.
