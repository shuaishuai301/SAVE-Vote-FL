# MNIST IID SAVE-Vote Ablation

The implementation is in `run_save_ablation.py`. It reuses `mnist_common.py`,
so every variant uses the same MNIST split, model, optimizer, poisoned clients,
server update, majority-vote aggregation, and Clean/Mixed/ASR evaluation.

## Variants

| Variant | Client selection | Reward | Weight update | Exploration |
|---|---|---|---|---|
| `random_k_mv` | Uniform random K | Logged only | Fixed | Uniform |
| `no_div` | SAVE adaptive | Agreement only | Exponential | Scheduled |
| `no_agr` | SAVE adaptive | Divergence score only | Exponential | Scheduled |
| `no_explore` | SAVE adaptive | Full | Exponential | Zero |
| `full` | SAVE adaptive | Agreement x divergence score | Exponential | Scheduled |

The SAVE constants match the finalized MNIST IID implementation:

```text
eta=0.02, tau=0.85, sigmoid_scale=24, window=32,
exploration=max(0.001, 0.10 * 0.995^round)
```

## Commands

Quick single-seed experiment at poison ratio 0.5:

```bash
python run_save_ablation.py --device cuda
```

Recommended paper experiment with three poison ratios and three seeds:

```bash
python run_save_ablation.py \
  --device cuda \
  --poison-ratios 0.1,0.5,0.9 \
  --seeds 42,52,62 \
  --continue-on-error
```

Run selected variants only:

```bash
python run_save_ablation.py \
  --device cuda \
  --variants no_div,no_agr,no_explore,full
```

Inspect the complete run matrix without training:

```bash
python run_save_ablation.py \
  --poison-ratios 0.1,0.5,0.9 \
  --seeds 42,52,62 \
  --dry-run
```

Results are stored under:

```text
results/save_ablation/poison_<exact-ratio>/seed_<seed>/<variant>/
```

Ratio directory names preserve the parsed ratio instead of rounding to one
decimal place: for example, `0.1`, `0.14`, and `1.0` use `poison_0.1`,
`poison_0.14`, and `poison_1.0`, respectively.

The consolidated table is:

```text
results/save_ablation/ablation_summary.csv
```

## Result integrity

Each run records its round count, poisoned-client IDs, seed, ratio, variant,
and SAVE constants in `ablation_config.json`. Without `--overwrite`, an
existing directory is skipped only when this metadata matches exactly and the
accuracy log reached the configured final round. A matching partial run is
restarted from round 0; missing, legacy, or conflicting metadata raises an
error and requires `--overwrite` or a different `--output-root`.

The summary excludes incomplete runs and legacy metadata without a round
count. Its last-20 statistics use training rounds only (round 0 is excluded).
The plotting script refuses duplicate variant/seed rows, unequal seed sets,
or mixed round counts and poisoned-client settings across the five variants.

Plot one poison ratio after all five variants finish:

```bash
python plot_save_ablation.py --poison-ratio 0.5 --use-last20
```

For the paper, report mean +/- standard deviation across seeds for Clean
Accuracy and ASR. Mixed Accuracy may be included as a supplementary metric.
