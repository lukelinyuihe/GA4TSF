# 函数验证记录

## 环境与命令

- 验证环境：Python 3.11.18、PyTorch 2.6.0、NumPy 2.2.6、pandas 2.2.3（Windows CPU；Python 包版本与 `requirements.txt` 兼容）。
- 命令：`uv run --python 3.11 --with numpy==2.2.6 --with pandas==2.2.3 --with torch==2.6.0 python -m unittest discover -s tests -v`
- 结果：6 个测试组全部通过，耗时 2.046 秒；用临时生成的标准格式 ETT CSV 和合成张量检查函数行为，没有启动完整真实数据集实验。

## 函数覆盖

| 函数/方法 | 验证方式 | 结果 |
| --- | --- | --- |
| `Config`、`validate_config`、`get_config` | 检查默认值、有效配置和非法配置 | 通过 |
| `ETTWindowDataset.__init__`、`__len__`、`__getitem__` | 检查样本数、窗口形状、越界行为 | 通过 |
| `load_ett_frame`、`split_boundaries`、`build_datasets` | 读取临时 CSV，检查切分、M/S 特征、标准化窗口和按任务覆盖的窗口长度 | 通过 |
| `MLPForecaster.__init__`、`forward`、`resize_horizon` | 检查固定/变化输入窗口、输出维度、预测长度重采样和非法参数 | 通过 |
| `resolve_device`、`seed_everything`、`evaluate` | 检查 CPU/CUDA 分支、随机种子复现、MSE 和空 loader 错误 | 通过 |
| `train_single_task`、`STL_baseline` | 在合成 ETT 数据上完成两轮短训练与测试集评估，检查模式校验 | 通过 |
| `pcgrad_step`、`train_multitask` | 检查 PCGrad 参数更新、空损失错误和多任务训练 | 通过 |
| `run_experiment` | 分别运行 STL 与两任务 PCGrad 分支；MTL 使用不同的任务窗口长度 | 通过 |
| 测试辅助函数 `make_frame` | 每个测试用例生成临时 ETT CSV | 通过 |

以上是轻量函数/集成验证，不代表在 Kaggle GPU 上完成了完整 ETT 训练；完整运行入口为 `python run.py`。
