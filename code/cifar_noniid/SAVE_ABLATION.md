# CIFAR-10 Non-IID SAVE-Vote Ablation

`run_save_ablation.py` reuses the local `cifar_common.py`. Therefore all five
variants use the same ResNet32 model, Dirichlet Non-IID split, optimizer,
poisoning pipeline, poisoned clients, server update, majority-vote aggregation,
BatchNorm-buffer synchronization, and Clean/Mixed/ASR evaluation.

## Variants

| Variant | Client selection | Reward | Weight update | Exploration |
|---|---|---|---|---|
| `random_k_mv` | Uniform random K | Logged only | Fixed | Uniform |
| `no_div` | SAVE adaptive | Agreement only | Exponential | Scheduled |
| `no_agr` | SAVE adaptive | Divergence score only | Exponential | Scheduled |
| `no_explore` | SAVE adaptive | Full | Exponential | Zero |
| `full` | SAVE adaptive | Agreement x divergence score | Exponential | Scheduled |

There is deliberately no `NoExp` variant.

## Default settings

The defaults match `Cifar_noniid/SAVE-Vote.py` and its local common config:

```text
dataset=CIFAR-10, partition=Dirichlet Non-IID, alpha=0.5,
data_split_seed=42, model=ResNet32, rounds=220, seed=42,
clients=7, selected_per_round=5, poisoned_clients=(5,6), poison_ratio=0.5,
local_lr=0.05, sign_server_lr=0.0012, sign_server_lr_floor=0.00005,
sign_server_lr_decay_power=2.0,
eta=0.08, tau=0.78, sigmoid_scale=24, window=32,
exploration=max(0.001, 0.005 * 0.995^round)
```

The ablation selection RNG is `np.random.RandomState(seed)`. This uses the same
numeric seed and the same NumPy random stream as the local main SAVE experiment.

## Commands

Run the default five variants at poison ratio 0.5:

```bash
python run_save_ablation.py --device cuda
```

Recommended multi-seed paper experiment:

```bash
python run_save_ablation.py \
  --device cuda \
  --poison-ratios 0.1,0.5,0.9 \
  --seeds 42,52,62 \
  --continue-on-error
```

Inspect the run matrix without loading data or training:

```bash
python run_save_ablation.py \
  --poison-ratios 0.1,0.5,0.9 \
  --seeds 42,52,62 \
  --dry-run
```

Results are written to:

```text
results/save_ablation/poison_<exact-ratio>/seed_<seed>/<variant>/
results/save_ablation/ablation_summary.csv
```

Ratio names retain their meaningful precision: for example, `0.1`, `0.14`,
and `1.0` are stored under `poison_0.1`, `poison_0.14`, and `poison_1.0`.
They never share a directory.

## Result integrity

Each run records its variant, ratio, seed, number of rounds, poisoned-client
IDs, all SAVE constants, `noniid_alpha`, and `data_split_seed` in
`ablation_config.json`. Without `--overwrite`, an existing directory is
skipped only when that metadata matches and the final round is complete.
Matching partial output is rerun; missing or conflicting metadata raises an
error and requires `--overwrite` or a different `--output-root`.

The summary excludes legacy, unknown, and incomplete variants, and its
last-20 statistics use training rounds only (round 0 is excluded). Plotting
requires exactly one row per variant and seed, identical seed sets across all
five variants, and consistent rounds, poisoned-client IDs, Dirichlet alpha,
and data-split seed.

Plot the five variants after they finish:

```bash
python plot_save_ablation.py --poison-ratio 0.5 --use-last20
```

For a paper, report mean +/- standard deviation across seeds for Clean Accuracy
and ASR. Mixed Accuracy can be kept as a supplementary metric.
