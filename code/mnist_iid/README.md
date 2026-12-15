# MNIST IID 完整实验

本目录包含 7 个可独立运行的 MNIST-IID 联邦学习实验。所有方法共享 `mnist_common.py` 中的模型、数据划分、后门攻击、评估和 CUDA 配置，只改变算法本身。

## 统一设定

- 默认随机种子为 `52`，实验开始时只设置一次，后续连续使用同一随机序列
- 7 个客户端，IID 等量随机划分
- 默认 400 轮，batch size 128，本地 epoch 1
- 客户端学习率固定为 `0.005`
- SignSGD-MV 和 SAGA-MV 的服务端学习率前 229 轮为 `0.0002`，第 230 轮直接降为 `0.00005`，随后余弦衰减至第 400 轮的 `0.00001`
- SignSGD-FD 的服务端学习率前 319 轮为 `0.0002`，第 320 轮直接降为 `0.00005`，随后余弦衰减至第 400 轮的 `0.00001`；其他 Sign 方法仍保持 `0.0002`
- SAVE-Vote 的服务端学习率前 350 轮为 `0.0002`，之后余弦衰减至第 400 轮的 `0.00005`
- Full-precision 方法使用 CIFAR-10 式模型差分混合：前 10 轮线性升至 `0.6`，随后慢余弦衰减，最低为 `0.06`
- 所有方法共享中等规模 CNN：`Conv(1→16) → Pool → Conv(16→32) → Pool → FC(128) → 10`，共 `206,922` 个参数
- 后门触发器为右下角 `7×7` 黑白棋盘格，与 CIFAR-10 的 `8×8/32×32` 触发器按图像尺寸等比例对应
- 恶意客户端 5、6
- 测试源标签 5/6/8，攻击目标标签 7
- 恶意客户端的所有本地训练样本都以 50% 概率投毒，不限定原始类别
- `accuracy`：与 CIFAR-10 同名、同含义的 Backdoor Testset Accuracy
- 额外记录 `clean_accuracy` 和 `asr`
- 准确率图只绘制 `accuracy`；`clean_accuracy` 和 `asr` 仅保留在 CSV 与终端日志中
- SAVE 使用 `eta=0.02`、`tau=0.85`、`gamma_sig=24.0`、`window=32`，探索率为 `max(0.001, 0.10 * 0.995^round)`，并额外保存客户端 `p_i,t` 图
- SignSGD-FD 使用 Scalar FD 适配：每轮等概率随机选择 5 个客户端，每个客户端维护一个历史符号一致率，聚合权重为 `log(agreement / (1 - agreement))`，并允许负权重
- `--device auto` 在 CUDA 可用时自动使用 GPU

## 独立运行

```bash
cd "code/mnist_iid"

python NoQuant-Clean.py --device cuda
python Original.py --device cuda
python NoQuant-FullGrad.py --device cuda
python SignSGD-MV.py --device cuda
python SignSGD-FD.py --device cuda
python SAGA-MV.py --device cuda
python SAVE-Vote.py --device cuda
```

先用 2 轮检查环境：

```bash
python SAVE-Vote.py --rounds 2 --device cuda
```

`--device cuda` 会强制使用 CUDA，如果 PyTorch 或 NVIDIA 驱动不支持则直接报错。

## 结果

每个方法的结果保存在 `results/<method>/`。所有方法完成后运行：

```bash
python plot_all_results.py
```

统一对比图和最终汇总保存在 `results/combined/`。
