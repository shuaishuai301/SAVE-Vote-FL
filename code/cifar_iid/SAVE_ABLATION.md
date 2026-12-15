# CIFAR-10 IID SAVE-Vote Ablation

The implementation is in `run_save_ablation.py`. It reuses
`cifar_common.py`, so all variants use the same ResNet32 model, IID split,
optimizer, poisoned clients, server update, BatchNorm-buffer aggregation,
majority-vote aggregation, and Clean/Mixed/ASR evaluation.

## Variants

| Variant | Client selection | Reward | Weight update | Exploration |
|---|---|---|---|---|
| `random_k_mv` | Uniform random K | Logged only | Fixed | Uniform |
| `no_div` | SAVE adaptive | Agreement only | Exponential | Scheduled |
| `no_agr` | SAVE adaptive | Divergence score only | Exponential | Scheduled |
| `no_explore` | SAVE adaptive | Full | Exponential | Zero |
| `full` | SAVE adaptive | Agreement x divergence score | Exponential | Scheduled |

The SAVE constants and sign-server schedule match the CIFAR-10 IID main
implementation:

```text
eta=0.08, tau=0.78, sigmoid_scale=24, window=32,
exploration=max(0.001, 0.005 * 0.995^round),
sign_server_lr=0.0012, sign_server_lr_floor=0.00005,
sign_server_lr_decay_power=2.0
```

The default experiment uses poison ratio 0.5, seed 42, 220 rounds, seven
clients, five selected clients per round, and poisoned clients 5 and 6.
The selection RNG is initialized as `RandomState(seed)`, matching the main
SAVE-Vote NumPy stream for the same seed.

## Commands

Run the default single-seed experiment:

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

Inspect the run matrix without downloading data or training:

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

Ratio names retain their meaningful precision: for example, `0.1`, `0.14`,
and `1.0` are stored under `poison_0.1`, `poison_0.14`, and `poison_1.0`.
They never share a directory.

The consolidated table is:

```text
results/save_ablation/ablation_summary.csv
```

## Result integrity

Each run records its variant, ratio, seed, number of rounds, poisoned-client
IDs, and all SAVE constants in `ablation_config.json`. Without `--overwrite`,
an existing directory is skipped only when that metadata matches and the final
round is complete. Matching partial output is rerun; missing or conflicting
metadata raises an error and requires `--overwrite` or a different
`--output-root`.

The summary excludes legacy, unknown, and incomplete variants, and its
last-20 statistics use training rounds only (round 0 is excluded). Plotting
requires exactly one row per variant and seed, identical seed sets across all
five variants, and consistent rounds and poisoned-client IDs.

Plot one poison ratio after all five variants finish:

```bash
python plot_save_ablation.py --poison-ratio 0.5 --use-last20
```

For the paper, report mean +/- standard deviation across seeds for Clean
Accuracy and ASR. Mixed Accuracy may be included as a supplementary metric.
