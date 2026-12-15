# CIFAR-10 IID experiments

This directory now follows the same structure as `Mnist_iid`:

- `cifar_common.py`: shared model, data, attack, training, evaluation, logging, and server code.
- One small entry script per method.
- New runs are written to `results/<method>/`.
- `plot_all_results.py` and `plot_fd_save_zoom.py` create `results/combined/`.

## Preserved CIFAR-specific settings

- ResNet32 model and BatchNorm-buffer aggregation.
- CIFAR-10 crop, flip, normalization, and random-erasing transforms.
- 8x8 checkerboard trigger with values `+2.5/-2.5`.
- Poison ratio `0.5`, source labels `5/6/8`, target label `7`.
- 220 rounds, seed 42, batch size 128, and existing CIFAR learning-rate schedules.
- SGD momentum, Nesterov, label smoothing, weight decay, and gradient clipping.

## Run

```bash
python -u NoQuant-Clean.py --device cuda
python -u Original.py --device cuda
python -u NoQuant-FullGrad.py --device cuda
python -u SignSGD-MV.py --device cuda
python -u SignSGD-FD.py --device cuda
python -u SAGA-MV.py --device cuda
python -u SAVE-Vote.py --device cuda
```

Every method now records mixed/backdoor-testset accuracy, clean accuracy, and ASR.

After all runs finish:

```bash
python plot_all_results.py
python plot_fd_save_zoom.py
```

The previous standalone implementations are preserved in `legacy_standalone/`.
The previous outputs are preserved under `legacy_results/` and are not
overwritten by the new structure.
