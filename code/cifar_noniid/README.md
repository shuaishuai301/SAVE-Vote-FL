# CIFAR-10 Non-IID experiments

This directory mirrors the `Cifar_iid` layout and shares one implementation
module, `cifar_common.py`, across every method.

The only dataset-level difference from `Cifar_iid` is the training split:

- Dirichlet label split with `alpha=0.5` and split seed `42`.
- Legacy Robin Hood balancing keeps client sample counts approximately equal.
- CIFAR-10 files are reused from `../Cifar_iid/data`.

All current model, optimizer, attack, evaluation, and method-specific settings
otherwise match their counterparts in `Cifar_iid`. Results are written under
`results/<method>/`.

## Methods

```bash
python -u Original.py --device cuda --rounds 220 --num-workers 2
python -u NoQuant-Clean.py --device cuda --rounds 220 --num-workers 2
python -u NoQuant-FullGrad.py --device cuda --rounds 220 --num-workers 2
python -u SignSGD-MV.py --device cuda --rounds 220 --num-workers 2
python -u SignSGD-FD.py --device cuda --rounds 220 --num-workers 2
python -u SAGA-MV.py --device cuda --rounds 220 --num-workers 2
python -u SAVE-Vote.py --device cuda --rounds 220 --num-workers 2
```

Generate the combined five-round-moving-average report with:

```bash
python -u plot_all_results.py
```

The previous standalone Non-IID scripts, results, plots, and notebooks are
preserved unchanged in `../历史文件/legacy_cifar_noniid/`.
