# SAVE-Vote: Mitigating Backdoor Attacks in Sign-Compressed Federated Learning

Code, experiment results and figures for the paper
**"Mitigating Backdoor Attacks in Sign-Compressed Federated Learning via Adaptive Client Selection"**.

SAVE-Vote (**S**ign **A**greement and **V**ariation-aware **E**xponential-weight client selection with
**Vote**-based aggregation) is a server-side defense for SignSGD-based federated learning. It scores
clients only from their 1-bit sign updates (sign agreement with the majority vote and divergence
concentration of sign transitions), uses these scores as rewards for exponential-weight client
selection, and aggregates the selected clients by coordinate-wise majority vote.

## Repository structure

```
SAVE-Vote-FL/
├── code/                         # one self-contained folder per experimental setting
│   ├── mnist_iid/
│   ├── mnist_noniid/
│   ├── cifar_iid/
│   └── cifar_noniid/
├── results/                      # raw logs and summaries behind every figure and table
│   ├── 1_main_comparison/        # Figs. 4-5, final-accuracy numbers in Sec. 5
│   ├── 2_poison_ratio/           # Fig. 6
│   ├── 3_per_class_backdoor/     # Fig. 7
│   ├── 4_ablation/               # ablation ASR table
│   └── 5_feature_umap/           # Fig. 2 (incl. the pretrained reference model)
├── figures/                      # the figures as they appear in the paper (vector PDF)
│   └── scripts/                  # scripts that render the paper figures from results/
├── requirements.txt
└── LICENSE
```

### `code/<setting>/`

Each setting folder is self-contained and shares one module for data split, model, backdoor
attack and evaluation (`mnist_common.py` or `cifar_common.py`).

| File | Method in the paper |
|---|---|
| `NoQuant-Clean.py` | Full-Precision (No Attack) |
| `Original.py` | SignSGD-MV (No Attack) |
| `NoQuant-FullGrad.py` | Full-Precision (No Defense) |
| `SignSGD-MV.py` | SignSGD-MV |
| `SignSGD-FD.py` | SignSGD-FD |
| `SAGA-MV.py` | SAGA+MV |
| `SAVE-Vote.py` | **SAVE-Vote (ours)** |
| `run_save_ablation.py` | Ablation: Random-K+MV, SAVE-NoDiv, SAVE-NoAgr, SAVE-Vote |
| `run_poison_sweep.py` | Poisoning-ratio sweep (10%-90%) |
| `mnist_iid/run_save_poison_sweep.py` | SAVE-Vote poisoning-ratio sweep on MNIST IID |
| `mnist_iid/run_per_class_backdoor.py` | Per-class backdoor robustness (Fig. 7) |
| `mnist_iid/run_three_group_gradient_umap.py` | Trains the clean reference model used by the Fig. 2 experiment (`--stage train`) |
| `mnist_iid/run_backdoor_gaussian_data_umap.py` | Feature-space UMAP of clean / backdoor / Gaussian-noise samples (Fig. 2) |
| `plotting/` | Plotting scripts for the corresponding results |

Each folder has its own `README.md` with the full configuration of that setting (rounds,
learning rates, model, trigger and method hyper-parameters).

### `results/`

Only data files are kept (`.csv`, `.json`, `.txt`), plus the reference model needed for Fig. 2.
All paper figures can be regenerated from these files (see `figures/` below).

| Folder | Contents | Used for |
|---|---|---|
| `1_main_comparison/<setting>/<method>/` | `accuracy_log.csv` (per-round backdoor-test accuracy, clean accuracy, ASR), `config.json`; for SAVE-Vote also `save_vote_state_log.csv` (per-round selection probabilities) | Figs. 4-5 |
| `1_main_comparison/<setting>/combined/final_summary.csv` | Final accuracy of all methods | Numbers in Sec. 5 |
| `2_poison_ratio/*_poison_ratio_summary.csv` | Final metrics of each method at poisoning ratios 10%-90% | Fig. 6 |
| `2_poison_ratio/mnist_iid_save_vote_raw_logs/` | Full logs of the SAVE-Vote runs on MNIST IID for every poisoning ratio | Fig. 6, Fig. 4a |
| `3_per_class_backdoor/mnist_iid/` | Per-class backdoor-test accuracy of every method | Fig. 7 |
| `4_ablation/*_ablation_summary.csv` | Final and last-20-round metrics of all ablation variants (column `last20_asr` is reported in the paper) | Ablation table |
| `5_feature_umap/` | UMAP coordinates and paired distances of the feature-space experiment | Fig. 2 |
| `5_feature_umap/reference_model/` | Clean MNIST IID reference model (`final_model.pt`, 220 rounds) used to extract the features, with its training log and config | Fig. 2 |

### `figures/`

The vector figures used in the manuscript (`fig1` ... `fig7`).

To regenerate the experiment figures (Figs. 2 and 4-7) from the data in `results/`:

```bash
python figures/scripts/make_paper_figures.py
```

The figures are written to `figures/regenerated/` with the same file names as in `figures/`.
The script runs the plotting code in `code/<setting>/plotting/` on the files in `results/` and only
changes labels, figure sizes and font sizes for the paper layout. No training is involved, and it
runs in a few seconds on a CPU.

Figs. 1 and 3 are diagrams: `draw_backdoor_attack.py` (Fig. 1) and `save_vote_flowchart_paper.py`
(Fig. 3).

## Setup

```bash
pip install -r requirements.txt
```

MNIST and CIFAR-10 are downloaded automatically by torchvision on first run. A CUDA GPU is
recommended (`--device cuda`); `--device auto` falls back to CPU.

## Running the experiments

```bash
cd code/mnist_iid            # or mnist_noniid, cifar_iid, cifar_noniid

# main comparison (one script per method)
python NoQuant-Clean.py --device cuda
python Original.py --device cuda
python NoQuant-FullGrad.py --device cuda
python SignSGD-MV.py --device cuda
python SignSGD-FD.py --device cuda
python SAGA-MV.py --device cuda
python SAVE-Vote.py --device cuda          # SAVE-Vote

# poisoning-ratio sweep and ablation
python run_poison_sweep.py --device cuda
python run_save_ablation.py --device cuda

# plots
python plotting/plot_all_results.py
```

Results are written to `code/<setting>/results/`. Quick environment check:
`python SAVE-Vote.py --rounds 2 --device cuda`.

## Reproducing Fig. 2 (feature-space UMAP)

The features are extracted with a clean full-precision model trained on MNIST IID for 220 rounds.
This model is included as `results/5_feature_umap/reference_model/final_model.pt`.

```bash
cd code/mnist_iid
python run_backdoor_gaussian_data_umap.py \
    --checkpoint ../../results/5_feature_umap/reference_model/final_model.pt --device auto
```

To train the reference model yourself instead:

```bash
python run_three_group_gradient_umap.py --stage train --rounds 220 \
    --output-root results/three_group_gradient_umap_220 --device cuda
```

## SAVE-Vote hyper-parameters

The values below are the constants at the top of each `SAVE-Vote.py` (also used by
`run_save_ablation.py` and the poisoning-ratio sweeps). The exploration rate in round *t* is
`max(0.001, exploration * 0.995^t)`.

| Setting | `eta` | `tau` | sigmoid scale | window | initial exploration |
|---|---|---|---|---|---|
| MNIST IID | 0.02 | 0.85 | 24 | 32 | 0.10 |
| MNIST Non-IID | 0.02 | 0.89 | 64 | 32 | 0.03 |
| CIFAR-10 IID | 0.08 | 0.78 | 24 | 32 | 0.005 |
| CIFAR-10 Non-IID | 0.08 | 0.78 | 24 | 32 | 0.005 |

## Notes on reproducing the reported numbers

- **MNIST IID, SAVE-Vote.** The SAVE-Vote curve in the MNIST IID main comparison is the 50%
  poisoning run of the SAVE-Vote poisoning-ratio sweep (`run_save_poison_sweep.py`), copied from
  `results/2_poison_ratio/mnist_iid_save_vote_raw_logs/poison_0.5/`
  (see `results/1_main_comparison/mnist_iid/sync_source.json`).
- **Ablation and poisoning-ratio sweeps** were run on a remote server. This repository contains the
  summary tables of these runs. The full per-round logs are included only for the MNIST IID
  SAVE-Vote sweep.
- Paths recorded in the logs (`output_dir`, `data_root`) are given relative to this repository,
  i.e. where the code in `code/<setting>/` writes its output.
- Default random seed: 52 (MNIST) and 42 (CIFAR-10); see each `config.json` for the exact seed of
  every run.

## Citation

If you use this code, please cite the paper (citation to be added after publication).

## License

This project is released under the [MIT License](LICENSE).
