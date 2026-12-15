# MNIST Non-IID 完整实验

本目录以 `Mnist_iid` 为模板，包含 7 个可独立运行的 MNIST Non-IID 联邦学习实验。除训练集划分外，模型、攻击、聚合算法、超参数、评估和记录方式均与 `Mnist_iid` 一致。

## Non-IID 划分

- 默认对每个数字类别分别采样对称狄利克雷分布，`alpha=0.5`
- `alpha` 越小，客户端的类别偏斜越强
- 狄利克雷初始划分后，使用 `noniid` 目录同款 Robin Hood balancing：从样本过多的客户端收集富余样本，再补给样本不足的客户端
- 60,000 个训练样本只分配一次且全部保留；7 个客户端的默认样本数为 `8572, 8572, 8572, 8571, 8571, 8571, 8571`
- 数据划分种子默认为 `42`，实验随机种子仍为 `52`
- 启动时会输出每个客户端的样本数和 0–9 标签计数，便于检查分布

## 与 IID 相同的设定

- 7 个客户端，默认 400 轮，batch size 128，本地 epoch 1
- 客户端学习率为 `0.005`
- SignSGD-MV 和 SAGA-MV 的服务端学习率前 229 轮为 `0.0002`，第 230 轮直接降为 `0.00005`，随后余弦衰减至第 400 轮的 `0.00001`
- SignSGD-FD 的服务端学习率前 319 轮为 `0.0002`，第 320 轮直接降为 `0.00005`，随后余弦衰减至第 400 轮的 `0.00001`
- SAVE-Vote 的服务端学习率前 350 轮为 `0.0002`，之后余弦衰减至第 400 轮的 `0.00005`
- 恶意客户端 5、6，源标签 5/6/8，目标标签 7，投毒比例 50%
- 共享同一 MNIST CNN、触发器、服务端更新、指标与结果格式

## 运行

```bash
cd "code/mnist_noniid"

python NoQuant-Clean.py --device auto
python Original.py --device auto
python NoQuant-FullGrad.py --device auto
python SignSGD-MV.py --device auto
python SignSGD-FD.py --device auto
python SAGA-MV.py --device auto
python SAVE-Vote.py --device auto
```

可以用参数调整 Non-IID 强度和划分种子：

```bash
python SAVE-Vote.py --rounds 2 --alpha 0.5 --data-split-seed 42 --device auto
```

结果保存在 `results/<method>/`。全部方法完成后运行 `python plot_all_results.py`生成统一对比图和汇总。
