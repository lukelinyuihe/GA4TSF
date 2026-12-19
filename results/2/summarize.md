# 结果对比

## 实验设置

| 设置项 | 2.1 | 2.2 | 2.3 | 2.4 | 2.5 | 2.6 | 2.7 | 2.8 |
|---|---|---|---|---|---|---|---|---|
| mode | stl | mtl | stl | stl | stl | mtl | mtl | mtl |
| training_method | baseline | baseline | ga | ga | ga | ga | ga | ga |
| ga_method | none | none | none | pcgrad | ours | none | pcgrad | ours |

## 实验结果

每组重复运行 20 次，Seeds 为 2026–2045。表中数值为均值 ± 总体标准差（ddof=0）；MSE / MAE 按此顺序合并在同一格。STL 的数据集信息记为 ETTh1，MTL 分别报告 ETTh1、ETTh2。

| 指标 | 2.1 | 2.2 | 2.3 | 2.4 | 2.5 | 2.6 | 2.7 | 2.8 |
|---|---|---|---|---|---|---|---|---|
| STL · ETTh1：test_mse / test_mae | 0.598490 ± 0.017445 / 0.563441 ± 0.009026 | — | 0.598851 ± 0.011978 / 0.564012 ± 0.008770 | 0.598913 ± 0.018746 / 0.562900 ± 0.008523 | 0.591781 ± 0.017513 / 0.554721 ± 0.009657 | — | — | — |
| MTL · ETTh1：test_mse / test_mae | — | 0.568751 ± 0.011969 / 0.550546 ± 0.006788 | — | — | — | 0.568494 ± 0.010078 / 0.549749 ± 0.006572 | 0.566559 ± 0.011783 / 0.549733 ± 0.007099 | 0.563028 ± 0.013171 / 0.546664 ± 0.009093 |
| MTL · ETTh2：test_mse / test_mae | — | 0.292223 ± 0.019997 / 0.401654 ± 0.016300 | — | — | — | 0.286440 ± 0.022024 / 0.393737 ± 0.018710 | 0.283811 ± 0.022183 / 0.392563 ± 0.019823 | 0.287543 ± 0.023242 / 0.395618 ± 0.020030 |
| epochs_trained | 8.8 ± 2.63818 | 10 ± 2.96648 | 9.1 ± 2.79106 | 9.45 ± 4.40993 | 9.45 ± 1.82962 | 8.95 ± 2.33399 | 8.95 ± 2.13249 | 10.2 ± 2.63818 |

## 图表

| 图表 | 2.1 | 2.2 | 2.3 | 2.4 | 2.5 | 2.6 | 2.7 | 2.8 |
|---|---|---|---|---|---|---|---|---|
| train_loss | <img src="./2.1/train_loss.png" alt="2.1 train_loss" width="180"> | <img src="./2.2/train_loss.png" alt="2.2 train_loss" width="180"> | <img src="./2.3/train_loss.png" alt="2.3 train_loss" width="180"> | <img src="./2.4/train_loss.png" alt="2.4 train_loss" width="180"> | <img src="./2.5/train_loss.png" alt="2.5 train_loss" width="180"> | <img src="./2.6/train_loss.png" alt="2.6 train_loss" width="180"> | <img src="./2.7/train_loss.png" alt="2.7 train_loss" width="180"> | <img src="./2.8/train_loss.png" alt="2.8 train_loss" width="180"> |
| valid_loss | <img src="./2.1/valid_loss.png" alt="2.1 valid_loss" width="180"> | <img src="./2.2/valid_loss.png" alt="2.2 valid_loss" width="180"> | <img src="./2.3/valid_loss.png" alt="2.3 valid_loss" width="180"> | <img src="./2.4/valid_loss.png" alt="2.4 valid_loss" width="180"> | <img src="./2.5/valid_loss.png" alt="2.5 valid_loss" width="180"> | <img src="./2.6/valid_loss.png" alt="2.6 valid_loss" width="180"> | <img src="./2.7/valid_loss.png" alt="2.7 valid_loss" width="180"> | <img src="./2.8/valid_loss.png" alt="2.8 valid_loss" width="180"> |
| conflict_ratio | <img src="./2.1/conflict_ratio.png" alt="2.1 conflict_ratio" width="180"> | <img src="./2.2/conflict_ratio.png" alt="2.2 conflict_ratio" width="180"> | <img src="./2.3/conflict_ratio.png" alt="2.3 conflict_ratio" width="180"> | <img src="./2.4/conflict_ratio.png" alt="2.4 conflict_ratio" width="180"> | <img src="./2.5/conflict_ratio.png" alt="2.5 conflict_ratio" width="180"> | <img src="./2.6/conflict_ratio.png" alt="2.6 conflict_ratio" width="180"> | <img src="./2.7/conflict_ratio.png" alt="2.7 conflict_ratio" width="180"> | <img src="./2.8/conflict_ratio.png" alt="2.8 conflict_ratio" width="180"> |

# AI 总结

8 组配置中，变化项是 mode、training_method 和 ga_method；其余列出的配置相同。各组均重复运行 20 次，使用 2026–2045 共 20 个种子。STL 的数据集信息记录为 ETTh1，MTL 则同时报告 ETTh1 和 ETTh2。

在 STL 的 ETTh1 结果中，baseline、ga + none、ga + pcgrad 的 MSE 均值都在 0.5985 左右，彼此差异很小。ga + ours 的 MSE 和 MAE 均值最低，分别为 0.591781 和 0.554721；相较 baseline，均值分别低约 0.0067 和 0.0087。各组标准差约为 0.012–0.019（MSE）和 0.009（MAE），大于或接近这些均值差异。

在 MTL 的 ETTh1 上，从 baseline 到 ga + none、pcgrad、ours，MSE 和 MAE 均值总体逐步下降，ga + ours 的两项均值最低。与 STL 的 ETTh1 均值相比，MTL 各组的两项误差均较低。ETTh2 上，三个 GA 设置的 MSE、MAE 均值都低于 baseline，其中 pcgrad 的均值最低；ours 略高于 pcgrad。ETTh2 各组的标准差约为 0.020–0.023（MSE）和 0.016–0.020（MAE），相对于组间均值差异较大。

训练损失在开始阶段快速下降，之后维持在较低范围内波动；部分曲线在后段的波动和标准差带有所扩大。验证损失均值随 epoch 上下变化，各组运行到的 epoch 范围不同，标准差带也有明显宽窄变化。冲突率均值多数在前几轮上升，随后大致在 0.39–0.43 区间波动。图中阴影表示 ±1 个标准差；各图的坐标范围和有效 epoch 范围不完全相同，横向比较时应结合坐标轴阅读。

这些结果报告了 20 次运行的均值和总体标准差，但没有提供逐种子指标或配对统计检验。均值差异可用于描述本批实验的趋势，不能仅据此确认差异具有统计显著性或由某一个配置项单独造成。