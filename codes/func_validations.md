# Config.__init__()

- **作用**：集中保存模型、任务、梯度对齐、数据窗口与训练超参，包括显存日志间隔。
- **测试输入**：创建配置对象，检查训练/对齐参数及显存日志间隔；另将 `memory_log_interval` 设为 `-1` 调用 `validate_config()`。
- **测试输出**：默认间隔为 `10`；负间隔抛出 `ValueError`。
- **判断**：训练流程、对齐方法、`ours` 超参数及显存日志间隔配置通过。

# validate_config()

- **作用**：检查模型名、训练流程、GA 方法、`ours` 的 K/R 范围及显存日志间隔。
- **测试输入**：合法 `ga_method="ours"` 配置，及非法 `training_method`、K 越界、负显存日志间隔配置。
- **测试输出**：合法配置返回 `None`；非法值抛出 `ValueError`。
- **判断**：训练流程、GA 方法、对齐超参数和显存日志间隔校验通过。

# get_config()

- **作用**：构造并校验 `config.py` 中当前填写的配置。
- **测试输入**：无。
- **测试输出**：返回包含 `training_method`、`ga_method`、`ours_k` 与 `ours_r` 的 `Config`。
- **判断**：入口可选择训练流程、梯度合并方式及 `ours` 约束参数，通过。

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

# split_boundaries()

- **作用**：按比例生成时间顺序的 train/validation/test 区间。
- **测试输入**：100 行，训练比例 0.6，验证比例 0.2。
- **测试输出**：`((0, 60), (60, 80), (80, 100))`。
- **判断**：区间计算通过。

# build_datasets()

- **作用**：读取特征、仅用训练段估计标准化参数，并构造三个滑窗数据集。
- **测试输入**：240 行、3 特征的合成 ETT CSV；另在 MTL 中为任务指定不同窗口。
- **测试输出**：默认窗口的样本数为 train 133、validation 45、test 45；任务窗口能覆盖全局长度。
- **判断**：数据读取、切分、标准化和任务窗口通过。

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

# STL_baseline()

- **作用**：用普通 batch loss 反向传播更新模型；逐样本梯度只用于记录冲突比例。
- **测试输入**：合成 ETTh1 数据（train/val/test 为 8/4/4 个窗口）、CPU、batch size 4、两轮训练。
- **测试输出**：返回有限的 `test_mse`、`test_mae`，并记录 step train loss 和 epoch 验证/冲突曲线。
- **判断**：普通 batch 梯度更新、冲突记录、早停和测试评估通过。

# STL_GA()

- **作用**：计算样本梯度并按 `config.ga_method` 合并后更新模型。
- **测试输入**：同上，配置 `training_method="ga"`，分别使用 `ga_method="none"`、`"pcgrad"` 和 `"ours"`。
- **测试输出**：返回测试指标和训练历史。
- **判断**：样本级梯度合并、冲突记录、早停和测试评估通过。

# MTL_baseline()

- **作用**：每步合并各任务 batch loss，单次反向传播更新共享模型；任务梯度只用于记录冲突比例。
- **测试输入**：合成 ETTh1/ETTh2，训练窗口数为 8/4，batch size 4；ETTh2 使用 `(seq_len, pred_len)=(3, 3)`。
- **测试输出**：每个任务均有有限的 test MSE、MAE；较短任务 loader 会循环取 batch，另有 step/epoch 历史。
- **判断**：联合损失普通反向传播、任务冲突记录及不同窗口适配通过。

# MTL_GA()

- **作用**：计算各任务梯度并按 `config.ga_method` 合并后更新共享模型。
- **测试输入**：同上，配置 `training_method="ga"`，分别使用 `ga_method="none"`、`"pcgrad"` 和 `"ours"`。
- **测试输出**：ETTh1、ETTh2 均返回测试指标及共同训练历史。
- **判断**：任务级梯度合并、冲突记录和测试评估通过。

# create_results_dir()

- **作用**：在结果根目录创建时间命名的实验目录。
- **测试输入**：同一个临时结果根目录连续创建两次。
- **测试输出**：得到两个不同目录。
- **判断**：时间命名和唯一性通过。

# write_results_markdown()

- **作用**：写入实验配置和指定的测试结果指标。
- **测试输入**：配置及 `test_mse`、`test_mae`、`epochs_trained`。
- **测试输出**：生成 `results.md`，包含配置和这三项指标，不含 `best_val_mse`。
- **判断**：Markdown 内容符合输出要求，通过。

# save_training_plots()

- **作用**：绘制 step train loss、epoch validation loss 和 epoch conflict ratio。
- **测试输入**：两点 train loss 和各一点 validation/conflict 历史。
- **测试输出**：生成非空 `train_loss.png`、`valid_loss.png`、`conflict_ratio.png`。
- **判断**：三张图均成功写入，通过。

# run_single()

- **作用**：根据 `mode` 和 `training_method` 选择 STL/MTL 的 baseline 或 GA 流程，再保存 Markdown 和图表。
- **测试输入**：STL/MTL 与 baseline/GA 配置；以替身训练函数验证四种入口分派，并在临时目录写结果文件。
- **测试输出**：返回对应训练指标与结果目录，生成 `results.md` 和训练曲线 PNG。
- **判断**：单次入口的配置分派和结果落盘通过；训练函数另以短 CPU 合成数据验证，未运行完整 ETT 训练。

# run_multiple()

- **作用**：对参数候选值求笛卡尔积，为每个组合复制并更新 `Config`，依次调用 `run_single()`。
- **测试输入**：`mode=["stl", "mtl"]`、`training_method=["baseline", "ga"]`；将 `run_single()` 替换为记录配置并返回结果的短函数。
- **测试输出**：调用四次，依次得到 STL baseline、STL GA、MTL baseline、MTL GA；四个结果各自带有 `sweep_parameters`。
- **判断**：参数组合数、逐组合更新、执行顺序和逐次调用通过。真实模型训练部分与 `run_single()` 分开验证。
