# 文件说明（Files）

| 文件 | 作用 |
|---|---|
| `config.py` | 集中设置实验模式、参数组合、重复次数、数据集、模型和训练超参数。通常只需修改此文件来切换实验。 |
| `data.py` | 下载缺失的 ETT-small 数据，读取数据、划分时间区间、标准化、构造滑动窗口并统计数据集信息。 |
| `model.py` | 定义 MLP 时序预测模型及输入、预测长度调整函数。 |
| `GA.py` | 计算样本/任务梯度、统计梯度冲突，并实现均值合并、断开计算图的一阶 PCGrad 和 `ours` 对齐。 |
| `train.py` | 定义 STL/MTL baseline、STL/MTL GA 四种训练流程，以及评估和随机种子函数。 |
| `results.py` | 创建实验结果目录，保存 `results.md` 和训练曲线图。 |
| `run.py` | 实验统一入口：`run_single()` 对一组设置执行不同 seed 的重复实验并汇总；`run_multiple()` 遍历参数组合。 |
| `requirements.txt` | 列出运行代码所需的 Python 库及版本。 |
| `func_validations.md` | 按函数记录测试输入、输出和通过情况。 |
| `.gitignore` | 忽略数据集、运行结果及 Python 缓存等文件。 |
| `README.md` | 说明项目文件结构和基本运行方法。 |

运行时，缺失的 ETT 数据会下载到 `dataset/ETT-small/`；每次实验的配置、指标和图表会保存到 `results/<时间戳>/`。

# 使用方法（Usage）

1. 在 `config.py` 中设置实验：
   - `RUN_TYPE`: `"single"` 运行当前实验设置；`"multiple"` 遍历 `MULTIPLE_CONFIG` 中的参数组合。它决定运行哪些设置。
   - `EXPERIMENT_REPETITIONS`: 每组设置执行多少次单次运行，默认 `1`。它不增加设置组数；第 1 次使用 `seed`，第 2 次使用 `seed + 1`，依此类推。
   - `mode`: `"stl"`（单任务）或 `"mtl"`（多任务）。
   - `training_method`: `"baseline"`（普通训练）或 `"ga"`（梯度对齐训练）。
   - `ga_method`: 仅在 `training_method="ga"` 时生效；`"none"` 表示对样本/任务梯度取均值，`"pcgrad"` 表示使用 PCGrad，`"ours"` 表示使用约束优化对齐。
   - `ours_k`、`ours_r`: `ga_method="ours"` 时分别设置 intransigence 余弦上界 `K∈[-1,1]` 和对齐梯度范数上界 `R>0`。
     `ours` 会固定一个参考梯度，调整当前梯度，在满足 K/R 约束的方向中尽量提高它与参考梯度的内积；多个样本/任务梯度按 PCGrad 的随机顺序逐个处理。
   - `memory_log_interval`: 训练时显存日志的间隔，默认 `0`（关闭）；设为 `1` 可查看每一步，也可设为其他正整数按间隔打印。日志包含当前已分配显存、缓存显存、本次采样 step 的峰值和设备剩余显存。
   - `seed`: 每组设置的起始 seed，与 `EXPERIMENT_REPETITIONS` 一起决定每次运行所用的 seeds。
   - 当 `EXPERIMENT_REPETITIONS=1` 时只运行一次，指标保持单次结果；大于 `1` 时，指标按均值 ± 总体标准差（`ddof=0`）汇总，图表显示均值和 ±1 标准差范围。
   - `datasets`: STL 使用列表中的第一个数据集；MTL 将列表中的数据集作为不同任务，例如 `("ETTh1", "ETTh2")`。
   - 其他数据窗口和训练超参数也在 `config.py` 中设置。
2. 批量运行时，在 `config.py` 的 `MULTIPLE_CONFIG` 中为每个参数填写候选值列表；程序会计算笛卡尔积并为每组设置保存一个汇总结果。不要把 `seed` 放入 `MULTIPLE_CONFIG`，重复 seed 由 `EXPERIMENT_REPETITIONS` 生成。例如 `mode=["stl", "mtl"]` 与 `training_method=["baseline", "ga"]` 会运行四组设置，每组各自重复指定次数。
   运行过程中会逐次打印实验设置和 seed；每次训练显示 epoch 进度条及当前验证损失。
3. 安装依赖并运行：

   ```bash
   pip install -r requirements.txt
   python run.py
   ```

在 Kaggle Notebook 中，先 `git pull` 获取代码，再执行上述依赖安装和 `python run.py`。之后新增或修改代码时，请同步维护本 README 中的文件说明和运行方式。
