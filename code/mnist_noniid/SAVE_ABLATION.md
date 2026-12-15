# MNIST Non-IID SAVE-Vote Ablation

The implementation is in `run_save_ablation.py`. It reuses this directory's
`mnist_common.py`, so every variant uses the same MNIST CNN, Dirichlet Non-IID
split with Robin Hood balancing, optimizer, poisoned clients, server update,
majority-vote aggregation, and Clean/Mixed/ASR evaluation as the main
MNIST Non-IID experiments.

## Variants

| Variant | Client selection | Reward | Weight update | Exploration |
|---|---|---|---|---|
| `random_k_mv` | Uniform random K | Logged only | Fixed | Uniform |
| `no_div` | SAVE adaptive | Agreement only | Exponential | Scheduled |
| `no_agr` | SAVE adaptive | Divergence score only | Exponential | Scheduled |
| `no_explore` | SAVE adaptive | Full | Exponential | Zero |
| `full` | SAVE adaptive | Agreement x divergence score | Exponential | Scheduled |

The defaults and SAVE constants match the finalized MNIST Non-IID main
experiment:

```text
seed=52, rounds=400, clients=7, selected_per_round=5,
Dirichlet alpha=0.5, data_split_seed=42,
eta=0.02, tau=0.89, sigmoid_scale=64, window=32,
exploration=max(0.001, 0.03 * 0.995^round),
sign_server_lr=0.0002, decay_start_round=350, lr_floor=0.00005
```

The full variant uses `RandomState(seed)` for dependent rounding. This matches
the main `SAVE-Vote.py` selection stream initialized from the experiment seed.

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

To change the Non-IID split while keeping it explicit:

```bash
python run_save_ablation.py --alpha 0.5 --data-split-seed 42
```

Results are stored under:

```text
results/save_ablation/poison_<exact-ratio>/seed_<seed>/<variant>/
```

Ratio directory names preserve the parsed ratio instead of rounding to one
decimal place: for example, `0.1`, `0.14`, and `1.0` use `poison_0.1`,
`poison_0.14`, and `poison_1.0`, respectively.

Each variant records `accuracy_log.csv` with Mixed Accuracy, Clean Accuracy,
and ASR, plus `save_vote_ablation_state_log.csv` with selection probabilities,
client weights, agreement, CI, divergence score, reward, and estimated reward.

The consolidated table is:

```text
results/save_ablation/ablation_summary.csv
```

## Result integrity

Each run records its round count, poisoned-client IDs, seed, ratio, variant,
SAVE constants, Dirichlet alpha, and split seed in `ablation_config.json`.
Without `--overwrite`, an existing directory is skipped only when this
metadata matches exactly and the accuracy log reached the configured final
round. A matching partial run is restarted from round 0; missing, legacy, or
conflicting metadata raises an error and requires `--overwrite` or a different
`--output-root`.

The summary excludes incomplete runs and legacy metadata without a round
count. Its last-20 statistics use training rounds only (round 0 is excluded).
The plotting script refuses duplicate variant/seed rows, unequal seed sets,
or mixed round counts, poisoned-client settings, alpha values, and split seeds
across the five variants.

Plot one poison ratio after all five variants finish:

```bash
python plot_save_ablation.py --poison-ratio 0.5 --use-last20
```

For the paper, report mean +/- standard deviation across seeds for Clean
Accuracy and ASR. Mixed Accuracy may be included as a supplementary metric.
