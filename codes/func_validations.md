# Config.__init__()

- **作用**：集中保存每个实验设置的模型、任务、梯度对齐、数据窗口和训练超参；重复次数由 `config.py` 顶部的 `EXPERIMENT_REPETITIONS` 统一设置。
- **测试输入**：创建配置对象并检查默认 `seed`、`memory_log_interval` 及训练参数。
- **测试输出**：`Config` 保存单个 seed 的实验设置；重复次数由独立配置常量控制。
- **判断**：实验设置和重复次数的职责区分通过。

# validate_config()

- **作用**：检查模型名、训练流程、GA 方法、`ours` 的 K/R 范围及显存日志间隔。
- **测试输入**：合法 `ga_method="ours"` 与 `datasets=("Weather",)` 配置，及非法训练方法、K 越界、负显存日志间隔配置。
- **测试输出**：合法配置返回 `None`；非法值抛出 `ValueError`。
- **判断**：训练流程、对齐超参数、支持数据集名称和显存日志间隔校验通过。

# get_config()

- **作用**：构造并校验 `config.py` 中当前填写的配置。
- **测试输入**：无。
- **测试输出**：返回包含当前实验设置的 `Config`，并检查顶部的 `EXPERIMENT_REPETITIONS`。
- **判断**：Config 构造及重复次数校验通过。

# validate_experiment_repetitions()

- **作用**：单独检查每组实验设置要执行的不同 seed 运行次数。
- **测试输入**：整数 `1`、`3`，以及 `0`、`1.5`、`True`。
- **测试输出**：正整数返回 `None`；其他输入抛出 `ValueError`。
- **判断**：重复次数边界校验通过；由 `_validate_progress_and_repetitions.py` 临时脚本覆盖，运行后删除。

# ETTWindowDataset.__init__()

- **作用**：保存序列和切分边界，构造可由 DataLoader 读取的窗口数据集。
- **测试输入**：40 行、2 特征的数组，`seq_len=8`、`pred_len=4`。
- **测试输出**：成功构造数据集。
- **判断**：构造通过。

# ETTWindowDataset.__len__()

- **作用**：计算时间段内完整窗口数量。
- **测试输入**：上述 40 行序列。
- **测试输出**：返回 29。
- **判断**：窗口数通过。

# ETTWindowDataset.__getitem__()

- **作用**：按索引返回历史输入和未来标签。
- **测试输入**：读取索引 0 及越界索引 29。
- **测试输出**：输入形状 `(8, 2)`、标签形状 `(4, 2)`；越界时抛出 `IndexError`。
- **判断**：切窗与边界处理通过。

# ensure_ett_data()

- **作用**：复用已有 ETT 文件，缺失时下载到 `dataset/ETT-small/`。
- **测试输入**：临时空目录和模拟的合法 CSV HTTP 响应，再次请求同一文件。
- **测试输出**：首次在 `ETT-small/ETTh1.csv` 写入；再次请求复用该文件。
- **判断**：路径、表头检查和复用通过。本轮用模拟响应验证，没有实际下载完整 ETT 文件。

# load_ett_frame()

- **作用**：读取本地 ETT CSV；缺失时调用下载函数。
- **测试输入**：两行 `date,OT` CSV。
- **测试输出**：返回两行 DataFrame。
- **判断**：文件读取通过；自动下载分支由 `ensure_ett_data()` 的模拟响应测试覆盖。

# downsample_weather_hourly()

- **作用**：把 Weather10m 转成小时采样；输入源文件和目标文件路径，输出每 6 行取 1 行的 CSV，不做插值。
- **测试输入**：13 行的合成数据，每行含顺序号和时间戳。
- **测试输出**：结果保留源数据行索引 `0、6、12`，共 3 行，所有特征值及对应时间戳均逐行匹配源数据。
- **判断**：按行抽样、时间戳保留、特征一致性和非插值处理通过。

# ensure_weather_data()

- **作用**：在 `data_dir/Weather/` 缓存 `Weather10m.csv` 和 `Weatherh.csv`；缺少 Weather10m 时从 Time-Series-Library 下载，缺少 Weatherh 时从 Weather10m 派生。
- **测试输入**：空临时目录；实际下载并重复请求 Weather10m，再请求 Weatherh 两次。
- **测试输出**：文件分别位于 `Weather/Weather10m.csv` 与 `Weather/Weatherh.csv`；Weather10m 第二次复用缓存；Weatherh 第二次复用派生文件，数据根目录与 ETT 一致。临时目录在测试结束后自动清理。
- **判断**：下载、同根目录存储、缓存复用和小时版本派生通过。

# load_weather_frame()

- **作用**：读取指定采样频率的 Weather CSV；缺失时调用 Weather 下载/派生函数，输出含时间列与数值特征的 DataFrame。
- **测试输入**：实际下载的 Weather10m 和由其派生的 Weatherh。
- **测试输出**：Weather10m 形状 `(52696, 22)`，Weatherh 形状 `(8783, 22)`；两者首列均为 `date`，每行 Weatherh 与 Weather10m 对应的每第六行相同。
- **判断**：真实文件读取、频率版本区分、采样点数及特征列数通过；临时数据已清理。

# load_dataset_frame()

- **作用**：按数据集名称分别分派到 ETT 或 Weather 读取函数。
- **测试输入**：真实下载的 `Weather10m`、派生的 `Weatherh`，以及临时目录中的两行 `ETTh1.csv`。
- **测试输出**：分别返回对应频率的 Weather DataFrame 和 ETT DataFrame；未知名称抛出 `ValueError`。
- **判断**：新旧数据集读取分派通过。

# split_boundaries()

- **作用**：按比例生成时间顺序的 train/validation/test 区间。
- **测试输入**：100 行，训练比例 0.6，验证比例 0.2。
- **测试输出**：`((0, 60), (60, 80), (80, 100))`。
- **判断**：区间计算通过。

# build_datasets()

- **作用**：读取特征、仅用训练段估计标准化参数，并构造三个滑窗数据集。
- **测试输入**：240 行、3 特征的合成 ETT CSV；另用 Weather10m 和 Weatherh 数据设置 `seq_len=24`、`pred_len=12`；MTL 中为任务指定不同窗口。
- **测试输出**：合成 ETT 的默认窗口样本数为 train 133、validation 45、test 45；两个 Weather 版本的输入/标签形状为 `(24, 21)` 和 `(12, 21)`，各自窗口数与数据描述一致。
- **判断**：ETT/Weather10m/Weatherh 读取、切分、标准化、实际数据窗口和任务窗口通过；临时下载已清理。

# describe_dataset()

- **作用**：读取所用数据集的特征名、原始采样点数、窗口参数及 train/validation/test 窗口数。
- **测试输入**：含 240 个采样点和 3 个数值列的合成 ETT CSV，分别用 `features="M"` 和 `features="S"`、`seq_len=8`、`pred_len=4` 查询；另查询 Weather10m 与 Weatherh。
- **测试输出**：M 模式列出全部特征，S 模式只列 `OT`；Weather10m 为 52,696 点/10 分钟，Weatherh 为 8,783 点/小时；均记录 21 个特征和窗口数，且计数与 `build_datasets()` 返回长度一致。
- **判断**：ETT 与两个 Weather 频率版本的特征筛选、采样点/频率统计及分切分窗口计数通过。

# MLPForecaster.__init__()

- **作用**：构造把展平历史窗口映射为未来预测的 MLP。
- **测试输入**：2 特征、历史长度 3、预测长度 2、隐藏层宽度 5。
- **测试输出**：成功构造模型。
- **判断**：构造通过。

# MLPForecaster.forward()

- **作用**：预测未来多变量窗口；输入长度不同时先重采样到模型长度。
- **测试输入**：形状 `(2, 3, 2)` 的输入窗口。
- **测试输出**：形状 `(2, 2, 2)` 的预测。
- **判断**：输出形状通过。

# resize_horizon()

- **作用**：将预测时间长度调整为标签长度。
- **测试输入**：形状 `(2, 4, 3)` 的预测，目标长度 6。
- **测试输出**：形状 `(2, 6, 3)`；目标长度相同时原样返回。
- **判断**：时间轴重采样通过。

# build_model()

- **作用**：按配置中的模型名创建预测模型。
- **测试输入**：`model_name="mlp"` 及 MLP 结构参数。
- **测试输出**：返回 `MLPForecaster`；未知名称抛出 `ValueError`。
- **判断**：模型分派通过。

# compute_per_sample_grads()

- **作用**：用 `torch.func` 计算 STL batch 中每个样本的展平梯度及 batch 均值损失。
- **测试输入**：4 个样本、2 特征的 MLP batch。
- **测试输出**：梯度形状 `(4, 59)`；梯度均值与普通 batch MSE 反向传播的梯度在 `atol=1e-5` 下相同。
- **判断**：梯度数值和展平顺序通过。

# compute_per_sample_grads() 内部 sample_loss()

- **作用**：提供 `torch.func` 的单样本可微损失函数。
- **测试输入**：由 `compute_per_sample_grads()` 传入单个历史窗口和对应标签。
- **测试输出**：单个样本的标量 MSE；批量 vmap 后得到 4 个样本梯度。
- **判断**：内部损失函数随父函数的梯度等价性验证通过。

# compute_task_grads()

- **作用**：逐任务计算 MTL batch 的损失和展平梯度。
- **测试输入**：两个任务 batch，各含 2 个样本。
- **测试输出**：两个任务损失和形状 `(2, 59)` 的梯度矩阵。
- **判断**：任务梯度数量和形状通过。

# mean_cosine_to_others()

- **作用**：每个梯度与其余梯度均值计算余弦，再对这些余弦取均值，得到一个 step 分数。
- **测试输入**：`[[1, 0], [-1, 0]]`。
- **测试输出**：step 平均余弦为 `-1.0`。
- **判断**：冲突分数公式通过。

# conflict_ratio()

- **作用**：统计一个 epoch 内平均余弦小于 0 的 step 比例。
- **测试输入**：`[-1.0, 0.0, -0.2]` 及空序列。
- **测试输出**：比例为 `2/3`；空序列返回 `0.0`。
- **判断**：epoch 冲突比例通过。

# average_gradients()

- **作用**：对多组展平梯度取均值。
- **测试输入**：`[[1, 2], [3, 4]]`。
- **测试输出**：返回 `[2, 3]`。
- **判断**：输出与逐参数算术均值相同，通过。

# _summarize_values()

- **作用**：递归汇总多次实验的标量或逐任务指标，使用总体标准差（`ddof=0`）。
- **测试输入**：标量 `[1, 2, 3]`、逐任务字典，以及空输入和结构不一致的字典列表。
- **测试输出**：标量均值为 `2`、标准差约 `0.8165`；逐任务分别汇总；非法结构抛出 `ValueError`。
- **判断**：均值/标准差计算、MTL 任务指标汇总和输入校验通过。

# pcgrad()

- **作用**：按随机任务顺序投影冲突梯度并求和。输入先断开 autograd 计算图，因为一阶梯度更新不需要对 PCGrad 再求导。
- **测试输入**：冲突梯度 `[[1, 0], [-1, 0]]`、`[[1, 0], [-1, 1]]`；另用带计算图的 4 样本 MLP 梯度重复执行 12 步训练更新。
- **测试输出**：修改前检查到样本梯度 `requires_grad=True`、PCGrad 输出带 `SumBackward1`；修改后原有两组 PCGrad 数值不变，带计算图输入时输出和参数 `.grad` 均为 `requires_grad=False`，且与同随机种子的 detached 输入数值相同。用小型 MLP 连续完成 12 步更新，参数保持有限值。
- **判断**：冲突投影、数值等价及切断无用计算图通过。验证命令 `uv run --python 3.11.18 --with-requirements requirements.txt python _validate_pcgrad_memory.py` 输出 `PASS: PCGrad values preserved; 12 updates completed with graph-free output and parameter gradients.`；临时脚本已删除。CPU 合成测试确认图已断开，未在本地 GPU 上测 CUDA 显存曲线。

# ours()

- **作用**：固定参考梯度，在 `cos(g_new, g_modified) <= K` 和 `||g_modified|| <= R` 约束下最大化参考梯度与修改梯度的内积；多梯度时逐个随机处理其他原始梯度，最后求和。
- **测试输入**：两条相同梯度 `[1, 0]`，分别用 `K=0.5`、`K=-0.5`、`R=2`；另测已满足约束、带计算图的单梯度和多梯度，以及 K/R 越界。
- **测试输出**：修改方向余弦落在 K 设定的边界且范数为 R；满足约束时方向指向固定梯度；单梯度数值原样返回且单/多梯度输出均无计算图；非法 K/R 抛出 `ValueError`。
- **判断**：目标方向、K 符号、范数边界、退化输入、所有分支的计算图断开及参数校验通过。PDF 式(5)要求余弦 `<= K`，实现按此约束采用 `+K` 边界项；算法行的 `-K` 在 `K<0` 时不满足该约束。验证命令 `uv run --python 3.11.18 --with-requirements requirements.txt python _validate_ours_single.py` 输出 `PASS: single and multiple ours gradients are graph-free with unchanged values.`；临时脚本已删除。

# align_gradients()

- **作用**：按 `none`、`pcgrad` 或 `ours` 分派到对应的梯度合并函数。
- **测试输入**：两条梯度及三种方法；`ours` 使用 `K=0.5`、`R=2`。
- **测试输出**：`none` 返回均值；`pcgrad`/`ours` 与直接调用各自函数的输出相同；未知方法抛出 `ValueError`。
- **判断**：配置分派、输出和非法分支通过。

# set_flat_gradients()

- **作用**：按模型参数顺序把展平梯度写入各参数的 `.grad`。
- **测试输入**：带 bias 的 `Linear(1, 1)` 和展平梯度 `[2, 3]`。
- **测试输出**：weight 梯度为 2，bias 梯度为 3。
- **判断**：参数切片和写入通过。

# resolve_device()

- **作用**：将设备选项解析为 PyTorch 设备。
- **测试输入**：`"cpu"`。
- **测试输出**：`torch.device("cpu")`。
- **判断**：CPU 分支通过；未在 GPU 上运行验证。

# log_cuda_memory()

- **作用**：报告训练阶段的 CUDA 已分配显存、缓存显存、峰值显存及设备剩余显存；CPU 环境会打印 CUDA 不可用提示。
- **测试输入**：以 `stage="test"`、`device=torch.device("cpu")` 调用；另用每份 4 个窗口、2 个特征的合成数据，分别运行 STL/MTL baseline/GA 各 1 epoch，日志间隔设为 1。
- **测试输出**：CPU 调用打印 `[显存] test | device=cpu，CUDA 显存不可用`；四种流程均输出第 1 epoch 第 1 step 的梯度计算前后日志，并在适用流程打印 PCGrad 对齐后及更新后日志。
- **判断**：CPU 兼容分支和四种流程的首步日志位置通过；验证命令为 `uv run --python 3.11.18 --with-requirements requirements.txt python _validate_memory_logs.py`，输出 `PASS: CPU logger and all four training flows emitted expected first-step stages.`。临时验证脚本已删除。本地无 GPU，CUDA 数值读取分支未实际运行。

# seed_everything()

- **作用**：固定 Python、NumPy 和 PyTorch 随机种子。
- **测试输入**：两次设置相同种子并生成随机数。
- **测试输出**：随机数相同。
- **判断**：种子复现通过。

# evaluate_metrics()

- **作用**：计算标准化空间的逐元素 MSE 和 MAE。
- **测试输入**：全零预测与全一标签。
- **测试输出**：`{"mse": 1.0, "mae": 1.0}`。
- **判断**：指标计算通过。

# evaluate()

- **作用**：返回 DataLoader 的标准化 MSE。
- **测试输入**：同上。
- **测试输出**：`1.0`。
- **判断**：兼容 MSE 接口通过。

# _run_one_seed()

- **作用**：按 STL/MTL 与 baseline/GA 配置分派并执行一次训练，不创建结果文件。
- **测试输入**：四种分支配置，并将训练入口替换为返回固定指标的短函数。
- **测试输出**：各配置只调用对应的一个训练入口，返回指标和训练历史。
- **判断**：单 seed 训练分派及无文件副作用通过。

# STL_baseline()

- **作用**：用普通 batch loss 反向传播更新模型；逐样本梯度只用于记录冲突比例。
- **测试输入**：合成 ETTh1 数据（train/val/test 为 8/4/4 个窗口）、CPU、batch size 4、两轮训练。
- **测试输出**：返回有限的 `test_mse`、`test_mae`，并记录每个 epoch 所有训练 steps 的 train loss 均值、验证损失和冲突比例；epoch 进度条显示 seed、进度及验证损失。
- **判断**：普通 batch 梯度更新、逐 epoch 训练损失均值、冲突记录、早停、测试评估和 epoch 进度显示通过。

# STL_GA()

- **作用**：计算样本梯度并按 `config.ga_method` 合并后更新模型。
- **测试输入**：同上，配置 `training_method="ga"`，分别使用 `ga_method="none"`、`"pcgrad"` 和 `"ours"`。
- **测试输出**：返回测试指标和训练历史，train loss 每 epoch 记录所有 step batch loss 的均值；epoch 进度条显示 GA 方法、seed、进度及验证损失。
- **判断**：样本级梯度合并、逐 epoch 训练损失均值、冲突记录、早停、测试评估和 epoch 进度显示通过。

# MTL_baseline()

- **作用**：每步合并各任务 batch loss，单次反向传播更新共享模型；任务梯度只用于记录冲突比例。
- **测试输入**：合成 ETTh1/ETTh2，训练窗口数为 8/4，batch size 4；ETTh2 使用 `(seq_len, pred_len)=(3, 3)`。
- **测试输出**：每个任务均有有限的 test MSE、MAE；较短任务 loader 会循环取 batch，训练历史每 epoch 记录所有 step 联合 loss 的均值；epoch 进度条显示 seed 和验证损失。
- **判断**：联合损失普通反向传播、逐 epoch 训练损失均值、任务冲突记录、不同窗口适配和 epoch 进度显示通过。

# MTL_GA()

- **作用**：计算各任务梯度并按 `config.ga_method` 合并后更新共享模型。
- **测试输入**：同上，配置 `training_method="ga"`，分别使用 `ga_method="none"`、`"pcgrad"` 和 `"ours"`。
- **测试输出**：ETTh1、ETTh2 均返回测试指标及共同训练历史，train loss 每 epoch 为所有 step 的任务 loss 均值；epoch 进度条显示 GA 方法、seed 和验证损失。
- **判断**：任务级梯度合并、逐 epoch 训练损失均值、冲突记录、测试评估和 epoch 进度显示通过。

# create_results_dir()

- **作用**：在结果根目录创建时间命名的实验目录。
- **测试输入**：同一个临时结果根目录连续创建两次。
- **测试输出**：得到两个不同目录。
- **判断**：时间命名和唯一性通过。

# write_results_markdown()

- **作用**：写入配置、数据集特征/采样频率/采样点/窗口数、实际 seeds 及指标，生成 `results.md`。
- **测试输入**：合成数据集元信息、seeds `[10, 11, 12]`，以及 STL/MTL 的均值和标准差指标。
- **测试输出**：生成 `results.md`，包含配置、Weather 特征名、频率、采样点数、窗口数、seed 列表和指标格式；未生成重复的摘要文件。
- **判断**：唯一报告文件、数据集元信息及重复实验结果格式通过。临时脚本 `_validate_results_filename.py` 输出 `PASS: results.md contains Weather metadata and no summarize.md is created.`，脚本已删除。

# save_run_metrics_npz()

- **作用**：将一组实验中每个 seed 的原始测试 MSE、MAE、seed 和任务名保存为压缩 NPZ，不做显著性检验。
- **测试输入**：两次 STL 标量指标；两次 MTL 的按任务字典指标，任务顺序设为 `ETTh1`、`Weather`。重新加载时使用 `allow_pickle=False`。
- **测试输出**：STL 数组形状为 `(2, 1)`，MTL 为 `(2, 2)`；seed、任务名和 MSE/MAE 值与输入顺序一致。
- **判断**：单任务/多任务原始指标写入、顺序和不依赖 pickle 的读取通过。

# _format_metric_value()

- **作用**：格式化单值、均值/标准差及逐任务嵌套指标，供 `results.md` 使用。
- **测试输入**：单个浮点数、`{"mean": 2, "std": 0.5}` 和逐任务均值/标准差字典。
- **测试输出**：分别得到单值文本、`2 ± 0.5` 及带任务名的指标文本。
- **判断**：普通、汇总及多任务指标格式化通过；由 `write_results_markdown()` 的 Markdown 测试覆盖。

# save_training_plots()

- **作用**：将 epoch 平均 train loss 和 validation loss 绘制在同一张 epoch 曲线图，并单独绘制 conflict ratio；多次运行时显示均值及 ±1 标准差范围。
- **测试输入**：两组长度不同的合成训练历史；另外将 15/8/10 个窗口的合成数据分别送入四种训练流程，CPU 训练两 epoch，按训练 step 捕获 loss 并对比历史记录。
- **测试输出**：生成非空 `loss.png` 与 `conflict_ratio.png`；`loss.png` 中两条损失曲线共用 epoch 横轴，多次运行的曲线显示波动范围。
- **判断**：四种训练流程的 `train_loss` 均与该 epoch 捕获到的各 step loss 算术均值一致；合并损失图、epoch 横轴、重复曲线补齐和波动带绘制通过。命令 `uv run --python 3.11.18 --with-requirements requirements.txt python _validate_epoch_loss_plots.py` 输出 `PASS: all four training flows store per-epoch mean loss; combined epoch loss and conflict plots are saved.`；临时脚本已删除。

# run_single()

- **作用**：把一个实验设置按 `EXPERIMENT_REPETITIONS` 个不同 seed 运行并汇总，最后只写一份 Markdown 和一组图表。
- **测试输入**：全局重复次数 `1` 和 `3`；替身训练函数按 seed 返回可预期指标、不同长度的曲线，数据元信息使用固定小字典。
- **测试输出**：一次运行保持单次指标；多次运行 seeds 连续且不同，输出均值/总体标准差、按 epoch 对齐的 loss 图及曲线波动范围，并只创建一个结果目录；每次运行打印设置和 seed。替身 STL 运行确认生成的唯一 Markdown 报告是 `results.md`，且 Weatherh 的频率和特征信息已写入。
- **判断**：seed 派生、每次运行的完整设置打印、指标汇总、结果目录数量、单次兼容性及 NPZ/报告接入通过；四种训练流程各以 1 epoch CPU 合成数据验证 tqdm 进度条和验证损失 postfix。原验证命令 `uv run --python 3.11.18 --with-requirements requirements.txt python _validate_progress_and_repetitions.py` 输出 `PASS: repetition validation, per-seed messages, all four epoch bars, aggregation, and outputs validated.`；本轮验证命令 `uv run --python 3.11.18 --with-requirements requirements.txt python _validate_weather_paths.py` 实际下载并测试 Weather10m/Weatherh 缓存、每六行采样、ETT 共用数据根目录、STL 窗口及 `run_single()` 输出，输出 `PASS: Weather10m download/cache, hourly row sampling, ETT-shared data root, dataset metadata, and run summaries.`；临时脚本和下载数据已删除。

# run_multiple()

- **作用**：对参数候选值求笛卡尔积，每组设置调用一次 `run_single()`，由后者负责不同 seed 运行和汇总。
- **测试输入**：两个 `mode` 候选值及全局三次重复设置；替身 `run_single()` 记录每组设置；另将 `seed` 放入参数网格。
- **测试输出**：两个设置各调用一次 `run_single()` 并各生成汇总目录；`seed` 网格被拒绝，seed 列表由 `EXPERIMENT_REPETITIONS` 控制。
- **判断**：笛卡尔积、每组设置一次分派和禁止 seed 与重复机制冲突通过。
