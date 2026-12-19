# 文件说明（Files）

| 文件 | 作用 |
|---|---|
| `config.py` | 集中设置实验模式、参数组合、重复次数、数据集、模型和训练超参数。包含可选数据集名称。通常只需修改此文件来切换实验。 |
| `data.py` | 分别下载并读取 ETT-small 与 Weather 数据，生成 Weather 小时采样版本，划分时间区间、标准化、构造滑动窗口并统计数据集信息。 |
| `model.py` | 定义 MLP 时序预测模型及输入、预测长度调整函数。 |
| `GA.py` | 计算样本/任务梯度、统计梯度冲突，并实现均值合并、断开计算图的一阶 PCGrad 和 `ours` 对齐。 |
| `train.py` | 定义 STL/MTL baseline、STL/MTL GA 四种训练流程，以及评估和随机种子函数。 |
| `results.py` | 创建实验结果目录，保存 `results.md`、每个 seed 的原始指标 `metrics.npz`，以及按 epoch 绘制的 loss/冲突曲线图。 |
| `run.py` | 实验统一入口：`run_single()` 对一组设置执行不同 seed 的重复实验并汇总；`run_multiple()` 遍历参数组合。 |
| `requirements.txt` | 列出运行代码所需的 Python 库及版本。 |
| `func_validations.md` | 按函数记录测试输入、输出和通过情况。 |
| `.gitignore` | 忽略数据集、运行结果及 Python 缓存等文件。 |
| `README.md` | 说明项目文件结构和基本运行方法。 |

运行时，缺失的 ETT 数据会下载到 `dataset/ETT-small/`；Weather 数据和派生数据放在同一个数据根目录下的 `dataset/Weather/`。`Weather10m.csv` 缺失时从 [Time-Series-Library Weather 基准](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/main/weather)下载；其 10 分钟版本有 52,696 个时间点、21 个特征，[数据许可为 CC BY 4.0](https://huggingface.co/datasets/thuml/Time-Series-Library)。`Weatherh.csv` 缺失时从 `Weather10m.csv` 每 6 行取 1 行生成，不插值。公开综述还列出了另一个 35,064 点、12 特征的小时级 Weather，但它是不同来源的数据，不是这个 TSLib 序列的 hourly sibling（[综述数据表](https://www.mdpi.com/2571-9394/5/1/17)）。Weather2K 则是另一套多站点基准，包含 15 个代表站点的 Weather2K-S 或 1,866 个站点的 Weather2K-R（[论文项目页](https://github.com/Xun-Zhu/weather2k)）；其 Hugging Face 数据需要申请访问并接受非商业科研许可，Weather2K-R 文件约 2.65 GB（[数据集许可说明](https://huggingface.co/datasets/BUPT-PRIS-727/Weather2K)），不适合作为当前代码的免配置小数据源。本项目先用同一 Weather 序列构造可复现的小时采样版。每组实验的配置、指标和图表会保存到 `results/<时间戳>/`。

每个实验结果目录生成 `results.md`，记录配置、所用特征名、频率、原始采样点数和 train/validation/test 滑窗数等信息。

结果图中，`loss.png` 将 train/validation loss 画在一起，横轴为 epoch；train loss 是该 epoch 所有训练 steps 的均值。`conflict_ratio.png` 单独记录每个 epoch 的梯度冲突比例。

每个结果目录还包含 `metrics.npz`，按 seed 保存原始 `test_mse`、`test_mae`。数组形状为 `(重复次数, 任务数)`，并附有 `seeds` 和 `task_names`；可通过 `np.load(path, allow_pickle=False)` 读取，供后续统计分析使用。

# 使用方法（Usage）

1. 在 `config.py` 中设置实验：
   - `RUN_TYPE`: `"single"` 运行当前实验设置；`"multiple"` 遍历 `MULTIPLE_CONFIG` 中的参数组合。它决定运行哪些设置。
   - `EXPERIMENT_REPETITIONS`: 每组设置执行多少次单次运行。它不增加设置组数；第 1 次使用 `seed`，第 2 次使用 `seed + 1`，依此类推。
   - `mode`: `"stl"`（单任务）或 `"mtl"`（多任务）。
   - `training_method`: `"baseline"`（普通训练）或 `"ga"`（梯度对齐训练）。
   - `ga_method`: 仅在 `training_method="ga"` 时生效；`"none"` 表示对样本/任务梯度取均值，`"pcgrad"` 表示使用 PCGrad，`"ours"` 表示使用约束优化对齐。
   - `ours_k`、`ours_r`: `ga_method="ours"` 时分别设置 intransigence 余弦上界 `K∈[-1,1]` 和对齐梯度范数上界 `R>0`。
     `ours` 会固定一个参考梯度，调整当前梯度，在满足 K/R 约束的方向中尽量提高它与参考梯度的内积；多个样本/任务梯度按 PCGrad 的随机顺序逐个处理。
   - `memory_log_interval`: 训练时显存日志的间隔，默认 `0`（关闭）；设为 `1` 可查看每一步，也可设为其他正整数按间隔打印。日志包含当前已分配显存、缓存显存、本次采样 step 的峰值和设备剩余显存。
   - `seed`: 每组设置的起始 seed，与 `EXPERIMENT_REPETITIONS` 一起决定每次运行所用的 seeds。
   - 当 `EXPERIMENT_REPETITIONS=1` 时只运行一次，指标保持单次结果；大于 `1` 时，指标按均值 ± 总体标准差（`ddof=0`）汇总，图表显示均值和 ±1 标准差范围。
   - `datasets`: 可选 `ETTh1`、`ETTh2`、`ETTm1`、`ETTm2`、`Weather10m`、`Weatherh`。STL 使用列表中的第一个数据集；MTL 将列表中的数据集作为不同任务，例如 `("ETTh1", "ETTh2")`。共享模型要求 MTL 任务具有相同的特征数；Weather 版本目前用于 STL。
   - `target`: 当 `features="S"` 时需与数据集列名一致。当前选用的 Autoformer/TSLib Weather 基准以湿球温度列 `OT` 作为 S/MS 预测目标，且 TSLib 数据加载器也将 `OT` 设为默认目标；因此默认保留 `OT`，不是为了和 ETT 共用名称。ETT 中 `OT` 表示变压器油温。`features="M"` 时该参数不参与选择。[TSLib 数据加载器](https://github.com/thuml/Time-Series-Library/blob/main/data_provider/data_loader.py)
   - 其他数据窗口和训练超参数也在 `config.py` 中设置。
2. 批量运行时，在 `config.py` 的 `MULTIPLE_CONFIG` 中为每个参数填写候选值列表；程序会计算笛卡尔积并为每组设置保存一个汇总结果。不要把 `seed` 放入 `MULTIPLE_CONFIG`，重复 seed 由 `EXPERIMENT_REPETITIONS` 生成。例如 `mode=["stl", "mtl"]` 与 `training_method=["baseline", "ga"]` 会运行四组设置，每组各自重复指定次数。
   运行过程中会逐次打印实验设置和 seed；每次训练显示 epoch 进度条及当前验证损失。
3. 安装依赖并运行：

   ```bash
   pip install -r requirements.txt
   python run.py
   ```

在 Kaggle Notebook 中，先 `git pull` 获取代码，再执行上述依赖安装和 `python run.py`。之后新增或修改代码时，请同步维护本 README 中的文件说明和运行方式。
