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

(Appended per step.)
