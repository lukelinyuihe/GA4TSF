# 结果对比

## 实验设置

| 设置项 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 | 1.6 | 1.7 | 1.8 |
|---|---|---|---|---|---|---|---|---|
| mode | stl | mtl | stl | stl | stl | mtl | mtl | mtl |
| training_method | baseline | baseline | ga | ga | ga | ga | ga | ga |
| ga_method | none | none | none | pcgrad | ours | none | pcgrad | ours |

## 实验结果

下表将 MSE / MAE 放在同一格。STL 的原始结果文件给出单个标量；MTL 的结果按 ETTh1、ETTh2 分别列出。空缺表示该实验的结果文件没有以这一口径报告。

| 指标（MSE / MAE） | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 | 1.6 | 1.7 | 1.8 |
|---|---|---|---|---|---|---|---|---|
| STL（原文件标量） | 0.593580 / 0.562517 | — | 0.590175 / 0.558114 | 0.569542 / 0.548696 | 0.604873 / 0.553664 | — | — | — |
| MTL · ETTh1 | — | 0.567644 / 0.549380 | — | — | — | 0.571133 / 0.546513 | 0.566255 / 0.544302 | 0.538883 / 0.532274 |
| MTL · ETTh2 | — | 0.307544 / 0.417961 | — | — | — | 0.301324 / 0.414035 | 0.307812 / 0.422563 | 0.362418 / 0.456437 |
| epochs_trained | 8 | 7 | 8 | 9 | 13 | 8 | 8 | 8 |

## 图表

| 图表 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 | 1.6 | 1.7 | 1.8 |
|---|---|---|---|---|---|---|---|---|
| train_loss | <img src="./1.1/train_loss.png" alt="1.1 train_loss" width="150"> | <img src="./1.2/train_loss.png" alt="1.2 train_loss" width="150"> | <img src="./1.3/train_loss.png" alt="1.3 train_loss" width="150"> | <img src="./1.4/train_loss.png" alt="1.4 train_loss" width="150"> | <img src="./1.5/train_loss.png" alt="1.5 train_loss" width="150"> | <img src="./1.6/train_loss.png" alt="1.6 train_loss" width="150"> | <img src="./1.7/train_loss.png" alt="1.7 train_loss" width="150"> | <img src="./1.8/train_loss.png" alt="1.8 train_loss" width="150"> |
| valid_loss | <img src="./1.1/valid_loss.png" alt="1.1 valid_loss" width="150"> | <img src="./1.2/valid_loss.png" alt="1.2 valid_loss" width="150"> | <img src="./1.3/valid_loss.png" alt="1.3 valid_loss" width="150"> | <img src="./1.4/valid_loss.png" alt="1.4 valid_loss" width="150"> | <img src="./1.5/valid_loss.png" alt="1.5 valid_loss" width="150"> | <img src="./1.6/valid_loss.png" alt="1.6 valid_loss" width="150"> | <img src="./1.7/valid_loss.png" alt="1.7 valid_loss" width="150"> | <img src="./1.8/valid_loss.png" alt="1.8 valid_loss" width="150"> |
| conflict_ratio | <img src="./1.1/conflict_ratio.png" alt="1.1 conflict_ratio" width="150"> | <img src="./1.2/conflict_ratio.png" alt="1.2 conflict_ratio" width="150"> | <img src="./1.3/conflict_ratio.png" alt="1.3 conflict_ratio" width="150"> | <img src="./1.4/conflict_ratio.png" alt="1.4 conflict_ratio" width="150"> | <img src="./1.5/conflict_ratio.png" alt="1.5 conflict_ratio" width="150"> | <img src="./1.6/conflict_ratio.png" alt="1.6 conflict_ratio" width="150"> | <img src="./1.7/conflict_ratio.png" alt="1.7 conflict_ratio" width="150"> | <img src="./1.8/conflict_ratio.png" alt="1.8 conflict_ratio" width="150"> |

# AI 总结

8 组配置中，除 mode、training_method、ga_method 外，其余列出的配置相同：模型为 MLP，数据集为 ETTh1 和 ETTh2，输入长度和预测长度均为 96，随机种子为 2026。各项误差指标在 STL 和 MTL 的文件中采用了不同的呈现方式：STL 是单个标量，MTL 则分别给出两个数据集的数值；原文件没有说明 STL 标量与 MTL 分数据集结果之间的聚合关系，因此这里不把两种口径直接混排或据此判断优劣。

在 STL 标量结果内部，1.4（ga + pcgrad）的 test_mse 和 test_mae 都是四个 STL 实验中最低的，分别为 0.569542 和 0.548696。1.3（ga + none）相较 1.1（baseline + none）两项误差略低；1.5（ga + ours）的 test_mse 最高，为 0.604873，但 test_mae 低于 1.1 和 1.3。这里描述的是这几次运行的观测值，不能单凭这些结果断定差异由某一种方法造成。

MTL 的结果因数据集而异。ETTh1 上，1.8（ga + ours）的 MSE 和 MAE 都最低，分别为 0.538883 和 0.532274。ETTh2 上，1.6（ga + none）两项最低，分别为 0.301324 和 0.414035；1.8 两项最高，分别为 0.362418 和 0.456437。因此，1.8 在 ETTh1 上的较低误差没有同时出现在 ETTh2 上，结果显示出数据集间的差异。

图表中，训练损失普遍在开始阶段快速下降，随后在较低区间内持续波动；验证损失曲线有升有降，没有一致的单调趋势。冲突率曲线也以波动为主，各实验的训练轮数不完全相同。各图的坐标轴范围和训练轮数不尽相同，横向查看时适合观察曲线形状；仅凭曲线在缩放后的图片中的高低，不宜比较精确数值。

每种配置目前只有一次运行。虽然配置中记录的随机种子相同，文件没有提供多次运行的波动范围；此外，mode、training_method 和 ga_method 在若干组之间同时变化。现有数据足以描述本次运行的指标和曲线差异，但不足以确认这些差异在重复实验中是否稳定，或将其归因于单一配置项。