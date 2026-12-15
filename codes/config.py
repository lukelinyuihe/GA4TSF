"""实验配置：修改本文件即可切换单任务/多任务与主要超参数。"""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass
class Config:
    """集中保存 ETT 实验参数；datasets 在 STL 中取首项，在 MTL 中作为任务列表。"""

    mode: str = "stl"  # "stl" 或 "mtl"
    data_dir: str = "./dataset"
    datasets: Tuple[str, ...] = ("ETTh1", "ETTh2")
    task_windows: Dict[str, Tuple[int, int]] = field(default_factory=dict)  # 每项为 (seq_len, pred_len)
    features: str = "M"  # "M": 预测全部传感器；"S": 只预测 target
    target: str = "OT"
    seq_len: int = 96
    pred_len: int = 96
    hidden_dims: Tuple[int, ...] = (256, 128)
    dropout: float = 0.1
    batch_size: int = 32
    epochs: int = 20
    patience: int = 5
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    train_ratio: float = 0.7
    val_ratio: float = 0.1
    seed: int = 2026
    num_workers: int = 0
    device: str = "auto"  # "auto", "cpu" 或 "cuda"


def validate_config(config: Config) -> None:
    """检查配置是否合法；输入 Config，参数有效时返回 None，否则抛出 ValueError。"""
    if config.mode not in {"stl", "mtl"}:
        raise ValueError("mode 必须是 'stl' 或 'mtl'")
    if not config.datasets:
        raise ValueError("datasets 至少需要包含一个 ETT 数据集")
    if any(name not in {"ETTh1", "ETTh2", "ETTm1", "ETTm2"} for name in config.datasets):
        raise ValueError("datasets 只支持 ETTh1、ETTh2、ETTm1、ETTm2")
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
    if not 0.0 <= config.dropout < 1.0:
        raise ValueError("dropout 必须位于 [0, 1)")
    if config.learning_rate <= 0 or config.weight_decay < 0:
        raise ValueError("learning_rate 必须为正数，weight_decay 不能为负数")
    if config.train_ratio <= 0 or config.val_ratio <= 0 or config.train_ratio + config.val_ratio >= 1:
        raise ValueError("train_ratio 与 val_ratio 必须为正数，且二者之和小于 1")
    if config.device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device 必须是 'auto'、'cpu' 或 'cuda'")


def get_config() -> Config:
    """返回默认实验配置；输入无，输出可直接传给训练入口的 Config。"""
    config = Config()
    validate_config(config)
    return config
