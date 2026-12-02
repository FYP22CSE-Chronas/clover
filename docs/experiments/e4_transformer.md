# E4: Temporal Transformer encoder — protocol and decision record

This protocol was written before any E4 run. Results are appended below as each step finishes, and the protocol itself is not edited to fit them.

## Question

Does replacing CLOVER's dilated causal CNN encoder with a Transformer encoder improve
CLOVER? Everything else stays as configured:
- the cross-series MLP (labour: mixer off, as in its paper config);
- the decoder;
- the Gaussian factor head;
- the CRPS objective and training schedule.

## The encoder (`encoder: transformer`, `model/encoders.py`)

The Transformer reads each series' input window with shared weights, like the CNN:
1. Each step is projected to `d_model`, and a learned position embedding is added.
2. The window passes through `tf_layers` pre-LayerNorm layers with 4 heads, a
   feed-forward width of `2 * d_model`, GELU and no dropout.
3. A final LayerNorm is applied, and the last step is read out. That is the step the
   causal CNN also returns.
4. The readout is projected to `temp_conv_channels`.

The output shape matches the CNN's, so no other module changes. Tests in
`tests/test_encoders.py` check that the default (CNN) model's parameter count and
seeded outputs are identical to `main`.

## Windows

The windows and origins are the GNN study's (`docs/experiments/gnn_validation.md`):

| Dataset | Eval origins (reported) | Dev origins (selection only) |
|---|---|---|
| labour | 0, 12, 24, 36 | 48, 60, 72 |
| traffic | 0, 7, 14, 21 | 28, 35, 42 |
| tourism_small | 0, 4, 8 | none: held out from selection |
| wiki2 | 0, 7, 14, 21 | 28, 35, 42 |

## Step 1 — selection (dev origins only)

- **Candidates:** `tf16x1`, `tf16x2`, `tf32x1`, `tf32x2` (`tf<d_model>x<layers>`).
  `tf16x1` is roughly parameter-matched to labour's CNN (3.2k vs 3.4k encoder
  parameters).
- **Runs:** every candidate, plus `cnn` as a reference, on labour, traffic and wiki2
  dev origins with seeds 0–4.
- **Rule:**
  - The chosen Transformer has the lowest mean rank of dev Overall sCRPS across the
    three datasets. A dataset's score is its mean over origins and seeds.
  - Ties go to fewer parameters.
  - `cnn` does not enter the ranking. The step chooses a Transformer; it does not
    decide whether the Transformer wins.

## Step 2 — evaluation (eval origins only)

- **Arms:** `cnn` against the chosen Transformer, on labour, traffic, tourism_small
  and wiki2, with seeds 0–4. Both arms run in the same invocation, so their timings
  are comparable.
- **Statistics:** as in the GNN study.
  - Per dataset: paired Wilcoxon over (origin, seed) cells, Holm-corrected across the
    four datasets.
  - Δ% with a bootstrap 95% CI that resamples origins, then seeds.
  - Mean ± sd across seeds for Overall, Top, Intermediate and Bottom.
  - Also reported: calibration, coherence error, parameter counts, train and
    inference time.
- **Decision:** the Transformer improves on a dataset only if Overall Δ% < 0 with a
  Holm-adjusted p < 0.05. E5 takes the encoder (CNN or Transformer) that this rule
  supports.

## Reproduce

```
python scripts/bench_arch.py --experiment e4 --roles dev --datasets labour traffic wiki2
python scripts/arch_analysis.py --jsonl results/arch/e4.jsonl --role dev --rank-exclude cnn
python scripts/bench_arch.py --experiment e4 --roles eval --arms cnn <chosen>
python scripts/arch_analysis.py --jsonl results/arch/e4.jsonl --base cnn
```

## Results

### Step 1 — selection (2026-12-01)

- **Runs:** 225 runs on dev origins only, with no failures. Full tables are in
  `results/e4_dev.md`.

Mean dev Overall sCRPS (rank among Transformers):

| Arm | labour | traffic | wiki2 | Mean rank | Encoder params |
|---|---|---|---|---|---|
| **tf16x1** | 0.0094 (1) | 0.0732 (1) | 0.3018 (4) | **2.00** | 3.2k / 3.4k / 2.9k |
| tf32x1 | 0.0099 (4) | 0.0789 (2) | 0.2838 (1) | 2.33 | ~10k |
| tf32x2 | 0.0099 (3) | 0.0820 (3) | 0.2915 (2) | 2.67 | ~19k |
| tf16x2 | 0.0096 (2) | 0.0840 (4) | 0.2928 (3) | 3.00 | ~5k |
| cnn (reference, not ranked) | 0.0091 | 0.0775 | 0.3048 | — | 3.4k / 0.7k / 0.3k |

**Chosen: `tf16x1`**, by the rule above.
- The choice is not robust. tf16x1 ranks last of the four Transformers on wiki2, and
  tf32x1 is 0.33 ranks behind it.
- The rule does not change after the fact, so tf16x1 goes to step 2.

### Step 2 — evaluation (2026-12-02)

- **Runs:** 150 runs, CNN vs `tf16x1` on eval origins, 5 seeds, with no failures.
  Full tables are in `results/e4_eval.md`.
- **Comparison:** Overall sCRPS, paired over (origin, seed) cells, with Holm
  correction across the four datasets.

| Dataset | CNN | tf16x1 | Δ% [95% CI] | Wins | p (Holm) |
|---|---|---|---|---|---|
| labour | 0.0097 | **0.0090** | **−7.6 [−13.1, −2.2]** | 16/20 | **0.002** |
| tourism_small (held out of selection) | 0.0849 | 0.0830 | −2.3 [−5.0, +2.4] | 12/15 | 0.144 |
| traffic | 0.0229 | 0.0226 | −1.3 [−9.0, +4.7] | 10/20 | 1.000 |
| wiki2 | 0.3494 | 0.3440 | −1.5 [−7.3, +4.3] | 11/20 | 1.000 |

**Decision:**
- The Transformer improves Overall sCRPS significantly on labour only. It is lower on
  the other three datasets, but not significantly.
- It is never significantly worse.
- The CNN stays CLOVER's default encoder. The rule needs a majority of datasets.
- **E5 uses `tf16x1`.** It is the only encoder with a significant Overall gain, and
  the CNN never beats it significantly.

**Level effects (Holm):**
- Top: labour −26.1% (p = 0.002); tourism_small −7.8% (p = 0.054).
- Bottom: labour −5.3% (p < 0.001); wiki2 −4.2% (p = 0.025).
- The Transformer's Overall sd across seeds is lower than the CNN's on every dataset.

**Cost:**
- About 2–3k more encoder parameters, under 1% of the total outside labour.
- Training time per step is 1.3× the CNN's on labour, 1.3× on tourism_small, 2.0× on
  wiki2 and 3.5× on traffic (L = 56).
- Inference time stays under 0.1 s per test window.
- Coherence error is ≤ 9e-7.

**Note:** the CNN arm reproduces the stage-1 MLP/`off` numbers exactly. The configs
are identical, so this confirms the runs are deterministic across invocations.

### Step 2b: tourism_large (2026-12-02)

40 eval runs, 5 seeds. tourism_large is held out from selection.

| Level | CNN | tf16x1 | Δ% [95% CI] | Wins | p |
|---|---|---|---|---|---|
| Overall | 0.1371 | 0.1365 | −0.4 [−2.4, +1.7] | 10/20 | 0.596 |
| Top (Country) | 0.0565 | 0.0558 | −1.2 [−14.2, +12.9] | 12/20 | 0.674 |
| Bottom | 0.2678 | 0.2683 | +0.2 [−0.7, +1.1] | 10/20 | 0.869 |

**Five-dataset Holm, Overall:**

| Dataset | Δ% | p (Holm) |
|---|---|---|
| labour | −7.6 | 0.002 |
| tourism_small | −2.3 | 0.192 |
| traffic | −1.3 | 1.000 |
| wiki2 | −1.5 | 1.000 |
| tourism_large | −0.4 | 1.000 |

- The Transformer is lower on 5 of 5 datasets.
- It is significant on labour only, and never significantly worse.
- **The decision is unchanged:** the CNN stays the default, and E5 uses `tf16x1`.
