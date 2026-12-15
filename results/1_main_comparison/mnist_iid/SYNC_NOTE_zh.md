# MNIST IID 主实验：SAVE-Vote 同步结果

本目录保留主实验其他六种方法的记录，将 SAVE-Vote 替换为投毒比例扫描中 50% 那组实验的完整结果。原实验目录未修改。

- SAVE 来源：../results/save_vote_poison_ratio_sweep/poison_0.5/save_vote/
- 其他方法来源：../results/<method>/
- SAVE 最后一轮 Backdoor Testset Accuracy：95.73%；最后 5 轮平均：95.786%。
- results/combined/：重绘的全部方法准确率对比图、FD 与 SAVE 对比图及最终数值汇总。
- results/save_vote/：同步的 CSV、TXT、原始配置，及依据同步日志重绘的准确率图和客户端选择概率图。
- 同步来源.json：数据来源与从全部 400 轮状态日志反推并验证的 SAVE 超参数。

全部方法对比图采用 5 轮滑动平均；FD 与 SAVE 对比图以及 SAVE 单独准确率图采用逐轮原始值。概率图直接使用状态日志中的 selection_probabilities。

原始日志及配置保持原样，里面的云端路径代表历史运行位置。此次操作是数据同步和重绘，没有重新训练，也没有统一其他方法与比例扫描实验的参数。

复绘：运行 python plot_all_results.py、python plot_fd_save_zoom.py 和 python plot_save_synced.py（需要 matplotlib）。
