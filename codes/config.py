"""实验配置：修改本文件即可切换任务与配置超参"""

from dataclasses import dataclass, field
import math
from typing import Dict, Tuple


# 以下是程序支持的数据集名称，供配置校验和数据加载分派使用；不要在这里选择实验数据。
# 当前实验的数据集请在 Config.datasets 中设置。
ETT_NAMES = frozenset({"ETTh1", "ETTh2", "ETTm1", "ETTm2"})
WEATHER_NAMES = frozenset({"Weather10m", "Weatherh"})
DATASET_NAMES = ETT_NAMES | WEATHER_NAMES


# RUN_TYPE 决定运行哪些实验设置：single 跑当前设置，multiple 遍历 MULTIPLE_CONFIG 的组合。
RUN_TYPE = "multiple"
# 每个实验设置执行多少次单次运行；与 RUN_TYPE 不同，它不增加设置组合，只改变 seed 重复次数。
EXPERIMENT_REPETITIONS = 20
# 每个键是一个实验设置参数；不要加入 seed，重复 seed 由 EXPERIMENT_REPETITIONS 自动生成。
MULTIPLE_CONFIG: Dict[str, list] = {
    "mode": ["stl", "mtl"],
    "training_method": ["baseline"],
    #"ga_method": ["none", "pcgrad", "ours"],
}

@dataclass # 自动生成_init_等
class Config:
    """超参配置"""

    mode: str = "stl"  # "stl" 或 "mtl"
    model_name: str = "mlp"
    training_method: str = "baseline"  # 训练流程：baseline 普通更新，ga 显式合并样本/任务梯度
    ga_method: str = "none"  # 仅用于 ga：none 取均值，pcgrad 或 ours 做梯度对齐
    ours_k: float = 0.0  # ours 的 intransigence 余弦上界 K，范围 [-1, 1]
    ours_r: float = 1.0  # ours 对齐后单个梯度的范数上界 R，必须大于 0
    data_dir: str = "./dataset"

    # ===== 数据集设置：换数据集时主要修改 datasets 和 target =====
    # 可选 ETTh1/ETTh2/ETTm1/ETTm2/Weather10m/Weatherh；STL 取首项，MTL 全部作为任务。
    datasets: Tuple[str, ...] = ("Weather10m", "Weatherh")
    # TSLib Weather 的 S/MS 基准默认目标是 OT（湿球温度），不是为复用 ETT 名称而选；ETT 的 OT 是油温。
    target: str = "OT"
    # M/S 选择预测全部特征或单个特征；使用 S 时检查并设置 target。
    features: str = "M"

    # ===== 窗口、模型和训练超参数 =====
    task_windows: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # 空字典，每项为 (seq_len, pred_len)，可以设置不同任务不同窗口长度
    seq_len: int = 96
    pred_len: int = 96
    hidden_dims: Tuple[int, ...] = (64, 32)
    dropout: float = 0.1
    batch_size: int = 8
    epochs: int = 50
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    seed: int = 2026  # 每组设置的起始 seed；第 1 次用 seed，第 2 次用 seed + 1，依此类推
    num_workers: int = 0
    memory_log_interval: int = 0  # CUDA 显存日志间隔：每 N 个训练 step 打印一次；0 表示关闭
    device: str = "auto"  # "auto", "cpu" 或 "cuda"


def validate_config(config: Config) -> None:
    """检查配置是否合法"""
    if config.mode not in {"stl", "mtl"}:
        raise ValueError("mode 必须是 'stl' 或 'mtl'")
    if config.model_name != "mlp":
        raise ValueError("当前只支持 model_name='mlp'")
    if config.training_method not in {"baseline", "ga"}:
        raise ValueError("training_method 必须是 'baseline' 或 'ga'")
    if config.ga_method not in {"none", "pcgrad", "ours"}:
        raise ValueError("ga_method 必须是 'none'、'pcgrad' 或 'ours'")
    if not -1.0 <= config.ours_k <= 1.0:
        raise ValueError("ours_k 必须位于 [-1, 1]")
    if not math.isfinite(config.ours_r) or config.ours_r <= 0:
        raise ValueError("ours_r 必须是正有限数")
    if not config.datasets:
        raise ValueError("datasets 至少需要包含一个数据集")
    if any(name not in DATASET_NAMES for name in config.datasets):
        supported = "、".join(sorted(DATASET_NAMES))
        raise ValueError(f"datasets 只支持：{supported}")
    if len(set(config.datasets)) != len(config.datasets):
        raise ValueError("datasets 不能重复")
    for name, window in (config.task_windows or {}).items():
        if name not in config.datasets or len(window) != 2 or min(window) <= 0:
            raise ValueError("task_windows 的键必须属于 datasets，值必须是正数 (seq_len, pred_len)")
    if config.features not in {"M", "S"}:
        raise ValueError("features 必须是 'M' 或 'S'")
    if config.seq_len <= 0 or config.pred_len <= 0 or config.batch_size <= 0:
        raise ValueError("seq_len、pred_len 和 batch_size 必须为正数")
    if config.epochs <= 0 or config.patience < 0:
        raise ValueError("epochs 必须为正数，patience 不能为负数")
    if not config.hidden_dims or any(width <= 0 for width in config.hidden_dims):
        raise ValueError("hidden_dims 必须是正整数序列")
    if config.num_workers < 0:
        raise ValueError("num_workers 不能为负数")
    if config.memory_log_interval < 0:
        raise ValueError("memory_log_interval 不能为负数")
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("dropout 必须位于 [0, 1)")
    if config.learning_rate <= 0 or config.weight_decay < 0:
        raise ValueError("learning_rate 必须为正数，weight_decay 不能为负数")
    if config.train_ratio <= 0 or config.val_ratio <= 0 or config.train_ratio + config.val_ratio >= 1:
        raise ValueError("train_ratio 与 val_ratio 必须为正数，且二者之和小于 1")
    if config.device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device 必须是 'auto'、'cpu' 或 'cuda'")


def get_config() -> Config:
    """检查、构造实验配置"""
    config = Config()
    validate_config(config)
    validate_experiment_repetitions(EXPERIMENT_REPETITIONS)
    return config


def validate_experiment_repetitions(repetitions: int) -> None:
    """检查每组设置的单 seed 运行次数；输入正整数次数，合法时返回 None，否则抛出 ValueError。"""
    if (
        not isinstance(repetitions, int)
        or isinstance(repetitions, bool)
        or repetitions < 1
    ):
        raise ValueError("EXPERIMENT_REPETITIONS 必须是大于等于 1 的整数")
