"""单任务训练流程、设备选择与预测误差评估。"""

from copy import deepcopy
from typing import Dict

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import Config
from data import build_datasets
from model import MLPForecaster, resize_horizon


def resolve_device(device_name: str) -> torch.device:
    """解析设备配置；输入 auto/cpu/cuda，输出可用 torch.device，不支持的 CUDA 配置会报错。"""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU")
    return torch.device(device_name)


def seed_everything(seed: int) -> None:
    """固定 Python 无关的 PyTorch 与 NumPy 随机种子；输入整数，输出 None。"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """计算 loader 上逐样本加权的 MSE；输入模型、数据加载器和设备，输出 Python 浮点数。"""
    model.eval()
    total_loss = 0.0
    total_items = 0
    criterion = nn.MSELoss(reduction="sum")
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            total_loss += criterion(resize_horizon(model(batch_x), batch_y.shape[1]), batch_y).item()
            total_items += batch_y.numel()
    if total_items == 0:
        raise ValueError("无法评估空 DataLoader")
    return total_loss / total_items


def train_single_task(model: nn.Module, train_loader: DataLoader,
                      val_loader: DataLoader, config: Config) -> dict:
    """训练单任务 MLP 并早停；输入模型、训练/验证 loader 和配置，输出最优验证结果及权重。"""
    device = resolve_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history = []

    for _epoch in range(config.epochs):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(resize_horizon(model(batch_x), batch_y.shape[1]), batch_y)
            loss.backward()
            optimizer.step()

        val_loss = evaluate(model, val_loader, device)
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    return {"best_val_loss": best_loss, "epochs_trained": len(history),
            "history": history, "state_dict": best_state}


def STL_baseline(config: Config) -> Dict[str, float]:
    """运行一个 ETT 单任务 MLP baseline；输入配置（取 datasets 首项），输出最佳验证与测试 MSE。"""
    if config.mode != "stl":
        raise ValueError("STL_baseline 要求 config.mode='stl'")
    seed_everything(config.seed)
    name = config.datasets[0]
    train_set, val_set, test_set = build_datasets(name, config)
    loader_args = {"batch_size": config.batch_size, "num_workers": config.num_workers}
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    model = MLPForecaster(
        train_set.values.shape[1], config.seq_len, config.pred_len,
        config.hidden_dims, config.dropout,
    )
    result = train_single_task(model, train_loader, val_loader, config)
    test_mse = evaluate(model, test_loader, resolve_device(config.device))
    return {"task": name, "best_val_mse": result["best_val_loss"],
            "test_mse": test_mse, "epochs_trained": result["epochs_trained"]}
