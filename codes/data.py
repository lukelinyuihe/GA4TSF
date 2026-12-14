"""ETT 数据读取、按时间切分、训练集标准化和滑窗数据集。"""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import Config


class ETTWindowDataset(Dataset):
    """ETT 连续序列滑窗；每个样本输入 [seq_len, 特征数]、标签 [pred_len, 特征数]。"""

    def __init__(self, values: np.ndarray, target_start: int, split_end: int,
                 seq_len: int, pred_len: int) -> None:
        """输入标准化序列与目标时间边界，输出可由 DataLoader 迭代的窗口集合。"""
        self.values = torch.as_tensor(values, dtype=torch.float32)
        self.target_start = max(target_start, seq_len)
        self.split_end = split_end
        self.seq_len = seq_len
        self.pred_len = pred_len

    def __len__(self) -> int:
        """返回目标区间内完整预测窗口数量；输入无，输出非负整数。"""
        return max(0, self.split_end - self.pred_len + 1 - self.target_start)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """按索引返回历史输入和紧随其后的预测目标张量；越界时遵循 PyTorch 索引约定。"""
        if index < 0 or index >= len(self):
            raise IndexError(index)
        target_begin = self.target_start + index
        input_begin = target_begin - self.seq_len
        x = self.values[input_begin:target_begin]
        y = self.values[target_begin:target_begin + self.pred_len]
        return x, y


def load_ett_frame(dataset: str, data_dir: str) -> pd.DataFrame:
    """读取标准 ETT CSV；输入数据集名和根目录，输出含 date 与数值列的 DataFrame。"""
    root = Path(data_dir)
    candidates = (root / f"{dataset}.csv", root / "ETT-small" / f"{dataset}.csv")
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        choices = ", ".join(str(item) for item in candidates)
        raise FileNotFoundError(f"找不到 {dataset}.csv，请将文件放在以下位置之一：{choices}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"ETT 文件没有数据：{path}")
    return frame


def split_boundaries(length: int, train_ratio: float, val_ratio: float) -> Tuple[Tuple[int, int], ...]:
    """按时间顺序计算 train/val/test 半开区间；输入总行数与比例，输出三个边界元组。"""
    train_end = int(length * train_ratio)
    val_end = int(length * (train_ratio + val_ratio))
    return ((0, train_end), (train_end, val_end), (val_end, length))


def build_datasets(dataset: str, config: Config) -> Tuple[ETTWindowDataset, ...]:
    """构建 ETT 的 train/val/test 窗口；输入数据集名和配置，输出三个标准化 Dataset。"""
    seq_len, pred_len = (config.task_windows or {}).get(
        dataset, (config.seq_len, config.pred_len),
    )
    frame = load_ett_frame(dataset, config.data_dir)
    if config.features == "S":
        if config.target not in frame.columns:
            raise ValueError(f"目标列 {config.target!r} 不在 {dataset}.csv 中")
        columns = [config.target]
    else:
        columns = [column for column in frame.columns if column.lower() != "date"]
    if not columns:
        raise ValueError(f"{dataset}.csv 中没有数值特征列")
    numeric = frame[columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError(f"{dataset}.csv 的特征列包含缺失值或非数值内容")
    values = numeric.to_numpy(dtype=np.float32)
    boundaries = split_boundaries(len(values), config.train_ratio, config.val_ratio)
    train_end = boundaries[0][1]
    mean = values[:train_end].mean(axis=0, keepdims=True)
    std = values[:train_end].std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    values = (values - mean) / std
    datasets = []
    for start, end in boundaries:
        datasets.append(ETTWindowDataset(values, start, end, seq_len, pred_len))
    if any(len(item) == 0 for item in datasets):
        raise ValueError("数据切分后至少有一个部分没有完整窗口，请缩短 seq_len/pred_len 或调整比例")
    return tuple(datasets)
