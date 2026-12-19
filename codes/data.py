"""定义数据相关函数：ETT/Weather 数据下载、采样、读取、切分与标准化。"""

from pathlib import Path
from typing import Tuple
import csv
import shutil
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import Config, ETT_NAMES, WEATHER_NAMES


ETT_BASE_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small"
WEATHER_URL = (
    "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/main/"
    "weather/weather.csv"
)


class ETTWindowDataset(Dataset):
    """定义ETT 连续序列滑窗的PyTorch 数据集；每个样本 [seq_len, 特征数]、标签 [pred_len, 特征数]。"""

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


def ensure_ett_data(dataset: str, data_dir: str) -> Path:
    """下载ETT数据集；输入名称和 dataset 根目录，输出本地 CSV 路径，下载失败时抛出异常。"""
    if dataset not in ETT_NAMES:
        raise ValueError(f"不支持的 ETT 数据集：{dataset}")
    root = Path(data_dir)
    candidates = (root / f"{dataset}.csv", root / "ETT-small" / f"{dataset}.csv")
    existing = next((item for item in candidates if item.is_file()), None)
    if existing is not None:
        return existing

    target = candidates[1]
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".csv.part")
    url = f"{ETT_BASE_URL}/{dataset}.csv"
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        with temporary.open("r", encoding="utf-8-sig", newline="") as downloaded:
            header = next(csv.reader(downloaded), [])
        if len(header) < 2 or header[0].strip().lower() != "date":
            raise ValueError("下载内容不是预期的 ETT CSV 格式")
        temporary.replace(target)
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"下载 {dataset} 失败，请检查网络连接或手动将 CSV 放入 {target.parent}"
        ) from error
    return target


def load_ett_frame(dataset: str, data_dir: str) -> pd.DataFrame:
    """读取ETT数据集，CSV格式；输入数据集名和根目录，输出 date 与数值列组成的 DataFrame。"""
    path = ensure_ett_data(dataset, data_dir)
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"ETT 文件没有数据：{path}")
    return frame


def downsample_weather_hourly(source_path: str | Path, target_path: str | Path) -> Path:
    """从 10 分钟 Weather CSV 生成小时版本；输入源/目标 CSV 路径，输出每 6 行取 1 行的 CSV 路径，不做插值。"""
    source = Path(source_path)
    target = Path(target_path)
    frame = pd.read_csv(source)
    if frame.empty or frame.columns[0].strip().lower() != "date":
        raise ValueError(f"Weather10m 文件格式无效：{source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".csv.part")
    try:
        frame.iloc[::6].to_csv(temporary, index=False)
        sampled = pd.read_csv(temporary)
        expected_rows = (len(frame) + 5) // 6
        if len(sampled) != expected_rows:
            raise ValueError("Weatherh 行数与每 6 行采样一次不一致")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return target


def ensure_weather_data(dataset: str, data_dir: str) -> Path:
    """确保 Weather10m/Weatherh CSV 已缓存；输入数据集名和 dataset 根目录，输出 `data_dir/Weather/<数据集>.csv` 路径。"""
    if dataset not in WEATHER_NAMES:
        raise ValueError(f"不支持的 Weather 数据集：{dataset}")
    root = Path(data_dir)
    target = root / "Weather" / f"{dataset}.csv"
    candidates = [root / f"{dataset}.csv", target]
    if dataset == "Weather10m":
        candidates.extend((root / "weather" / "weather.csv", root / "weather.csv"))
    existing = next((item for item in candidates if item.is_file()), None)
    if existing is not None:
        if existing != target:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(existing, target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    if dataset == "Weatherh":
        source = ensure_weather_data("Weather10m", data_dir)
        return downsample_weather_hourly(source, target)

    temporary = target.with_suffix(".csv.part")
    try:
        with (
            urlopen(WEATHER_URL, timeout=60) as response,
            temporary.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        with temporary.open("r", encoding="utf-8-sig", newline="") as downloaded:
            header = next(csv.reader(downloaded), [])
        if len(header) < 2 or header[0].strip().lower() != "date":
            raise ValueError("下载内容不是预期的 Weather CSV 格式")
        temporary.replace(target)
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(
            f"下载 Weather10m 失败，请检查网络连接或手动将 CSV 放入 {target.parent}"
        ) from error
    return target


def load_weather_frame(dataset: str, data_dir: str) -> pd.DataFrame:
    """读取指定频率的 Weather 数据；输入 Weather10m/Weatherh 名称和根目录，输出 date 与数值特征 DataFrame。"""
    path = ensure_weather_data(dataset, data_dir)
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{dataset} 文件没有数据：{path}")
    return frame


def load_dataset_frame(dataset: str, data_dir: str) -> pd.DataFrame:
    """按名称读取已支持数据集；输入 ETT 或 Weather 名称及根目录，输出对应 CSV 的 DataFrame。"""
    if dataset in ETT_NAMES:
        return load_ett_frame(dataset, data_dir)
    if dataset in WEATHER_NAMES:
        return load_weather_frame(dataset, data_dir)
    raise ValueError(f"不支持的数据集：{dataset}")


def split_boundaries(length: int, train_ratio: float, val_ratio: float) -> Tuple[Tuple[int, int], ...]:
    """按时间顺序计算 train/val/test 半开区间；输入总行数与比例，输出三个边界元组。"""
    train_end = int(length * train_ratio)
    val_end = int(length * (train_ratio + val_ratio))
    return ((0, train_end), (train_end, val_end), (val_end, length))


def build_datasets(dataset: str, config: Config) -> Tuple[ETTWindowDataset, ...]:
    """构建 ETT 或不同频率 Weather 的 train/val/test 窗口；输入数据集名和配置，输出三个标准化 Dataset（仅用训练段估计标准化参数）。"""
    seq_len, pred_len = (config.task_windows or {}).get(
        dataset, (config.seq_len, config.pred_len),
    )
    frame = load_dataset_frame(dataset, config.data_dir)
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


def describe_dataset(dataset: str, config: Config) -> dict:
    """汇总实验数据列、频率、采样点和滑窗数；输入数据集名及配置，输出结果报告所需的元数据字典。"""
    frame = load_dataset_frame(dataset, config.data_dir)
    if config.features == "S":
        if config.target not in frame.columns:
            raise ValueError(f"目标列 {config.target!r} 不在 {dataset}.csv 中")
        columns = [config.target]
    else:
        columns = [column for column in frame.columns if column.lower() != "date"]

    seq_len, pred_len = (config.task_windows or {}).get(
        dataset, (config.seq_len, config.pred_len),
    )
    split_names = ("train", "validation", "test")
    window_counts = {}
    for split_name, (start, end) in zip(
        split_names, split_boundaries(len(frame), config.train_ratio, config.val_ratio),
    ):
        target_start = max(start, seq_len)
        window_counts[split_name] = max(0, end - pred_len + 1 - target_start)

    return {
        "dataset": dataset,
        "frequency": {
            "ETTh1": "1 hour",
            "ETTh2": "1 hour",
            "ETTm1": "15 minutes",
            "ETTm2": "15 minutes",
            "Weather10m": "10 minutes",
            "Weatherh": "1 hour (every sixth Weather10m row)",
        }[dataset],
        "features": columns,
        "feature_count": len(columns),
        "time_points": len(frame),
        "seq_len": seq_len,
        "pred_len": pred_len,
        "window_counts": window_counts,
        "total_windows": sum(window_counts.values()),
    }
