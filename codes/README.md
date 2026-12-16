# 文件说明（Files）

| 文件 | 作用 |
|---|---|
| `config.py` | 集中设置实验模式、训练流程、数据集、模型和训练超参数。通常只需修改此文件来切换实验。 |
| `data.py` | 下载缺失的 ETT-small 数据，读取数据、划分时间区间、标准化并构造滑动窗口。 |
| `model.py` | 定义 MLP 时序预测模型及输入、预测长度调整函数。 |
| `GA.py` | 计算样本/任务梯度、统计梯度冲突，并实现均值合并与 PCGrad。 |
| `train.py` | 定义 STL/MTL baseline、STL/MTL GA 四种训练流程，以及评估和随机种子函数。 |
| `results.py` | 创建实验结果目录，保存 `results.md` 和训练曲线图。 |
| `run.py` | 实验统一入口：读取配置、选择训练流程并保存结果。 |
| `requirements.txt` | 列出运行代码所需的 Python libraries 及版本。 |
| `func_validations.md` | 按函数记录测试输入、输出和通过情况。 |
| `.gitignore` | 忽略数据集、运行结果及 Python 缓存等文件。 |
| `README.md` | 说明项目文件结构和基本运行方法。 |

运行时，缺失的 ETT 数据会下载到 `dataset/ETT-small/`；每次实验的配置、指标和图表会保存到 `results/<时间戳>/`。

# 使用方法（Usage）

1. 在 `config.py` 中设置实验：
   - `mode`: `"stl"`（单任务）或 `"mtl"`（多任务）。
   - `training_method`: `"baseline"`（普通训练）或 `"ga"`（梯度对齐训练）。
   - `ga_method`: 仅在 `training_method="ga"` 时生效；`"none"` 表示对样本/任务梯度取均值，`"pcgrad"` 表示使用 PCGrad。
   - `datasets`: STL 使用列表中的第一个数据集；MTL 将列表中的数据集作为不同任务，例如 `("ETTh1", "ETTh2")`。
   - 其他数据窗口和训练超参数也在 `config.py` 中设置。
2. 安装依赖并运行：

   ```bash
   pip install -r requirements.txt
   python run.py
   ```

在 Kaggle Notebook 中，先 `git pull` 获取代码，再执行上述依赖安装和 `python run.py`。之后新增或修改代码时，请同步维护本 README 中的文件说明和运行方式。
