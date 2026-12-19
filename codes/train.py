"""定义 STL/MTL baseline 与梯度对齐训练流程及评估函数。"""

from copy import deepcopy

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import Config
from data import build_datasets
from GA import (align_gradients, compute_per_sample_grads, compute_task_grads,
                conflict_ratio, mean_cosine_to_others, set_flat_gradients)
from model import build_model, resize_horizon


def resolve_device(device_name: str) -> torch.device:
    """解析设备配置；输入 auto/cpu/cuda，输出可用 torch.device，不支持的 CUDA 配置会报错。"""
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前环境没有可用 GPU")
    return torch.device(device_name)


def log_cuda_memory(stage: str, device: torch.device) -> None:
    """打印训练阶段的 GPU 显存；输入阶段说明和设备，输出 allocated/reserved/peak/free 用量到控制台。"""
    if device.type != "cuda" or not torch.cuda.is_available():
        print(f"[显存] {stage} | device={device.type}，CUDA 显存不可用")
        return

    gib = 1024 ** 3
    allocated = torch.cuda.memory_allocated(device) / gib
    reserved = torch.cuda.memory_reserved(device) / gib
    peak = torch.cuda.max_memory_allocated(device) / gib
    free, total = torch.cuda.mem_get_info(device)
    print(
        f"[显存] {stage} | allocated={allocated:.2f} GiB，"
        f"reserved={reserved:.2f} GiB，peak={peak:.2f} GiB，"
        f"device_free={free / gib:.2f}/{total / gib:.2f} GiB"
    )


def seed_everything(seed: int) -> None:
    """固定 Python、NumPy 与 PyTorch 随机种子；输入整数，输出 None。"""
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """计算标准化空间的 MSE、MAE；输入模型、数据加载器和设备，输出逐元素平均指标字典。"""
    model.eval()
    squared_error = 0.0
    absolute_error = 0.0
    total_items = 0
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            prediction = resize_horizon(model(batch_x), batch_y.shape[1])
            difference = prediction - batch_y
            squared_error += difference.square().sum().item()
            absolute_error += difference.abs().sum().item()
            total_items += batch_y.numel()
    if total_items == 0:
        raise ValueError("无法评估空 DataLoader")
    return {"mse": squared_error / total_items, "mae": absolute_error / total_items}


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """计算 loader 的标准化 MSE；输入模型、数据加载器和设备，输出 Python 浮点数。"""
    return evaluate_metrics(model, loader, device)["mse"]


def STL_baseline(config: Config) -> dict:
    """运行 STL 普通 batch 反向传播 baseline；输入实验配置，输出测试指标、训练历史和训练轮数。"""
    if config.mode != "stl":
        raise ValueError("STL_baseline 要求 config.mode='stl'")
    seed_everything(config.seed)
    train_set, val_set, test_set = build_datasets(config.datasets[0], config)
    loader_args = {"batch_size": config.batch_size, "num_workers": config.num_workers}
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    model = build_model(
        config.model_name, train_set.values.shape[1], train_set.seq_len,
        train_set.pred_len, config.hidden_dims, config.dropout,
    )
    device = resolve_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history = {"train_loss": [], "valid_loss": [], "conflict_ratio": []}
    global_step = 0

    epoch_progress = tqdm(
        range(config.epochs), desc=f"STL baseline | seed={config.seed}",
        unit="epoch", leave=True,
    )
    for epoch_index in epoch_progress:
        model.train()
        epoch_train_losses = []
        step_cosines = []
        for step_index, (batch_x, batch_y) in enumerate(train_loader, start=1):
            global_step += 1
            should_log_memory = (
                config.memory_log_interval > 0
                and (global_step - 1) % config.memory_log_interval == 0
            )
            if should_log_memory:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                log_cuda_memory(
                    f"STL baseline epoch={epoch_index + 1} step={step_index}: 样本梯度计算前",
                    device,
                )
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            sample_grads, _ = compute_per_sample_grads(model, criterion, batch_x, batch_y)
            if should_log_memory:
                log_cuda_memory(
                    f"STL baseline epoch={epoch_index + 1} step={step_index}: 样本梯度计算后",
                    device,
                )
            step_cosines.append(mean_cosine_to_others(sample_grads))

            prediction = resize_horizon(model(batch_x), batch_y.shape[1])
            loss = criterion(prediction, batch_y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_train_losses.append(float(loss.detach().item()))
            if should_log_memory:
                log_cuda_memory(
                    f"STL baseline epoch={epoch_index + 1} step={step_index}: optimizer 更新后",
                    device,
                )

        history["train_loss"].append(sum(epoch_train_losses) / len(epoch_train_losses))
        val_loss = evaluate(model, val_loader, device)
        epoch_progress.set_postfix(val_loss=f"{val_loss:.6f}")
        history["valid_loss"].append(val_loss)
        history["conflict_ratio"].append(conflict_ratio(step_cosines))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    metrics = evaluate_metrics(model, test_loader, device)
    return {"test_mse": metrics["mse"], "test_mae": metrics["mae"],
            "epochs_trained": len(history["valid_loss"]), "history": history}


def STL_GA(config: Config) -> dict:
    """运行 STL 样本梯度对齐训练；输入含 ga_method 的实验配置，输出测试指标、训练历史和训练轮数。"""
    if config.mode != "stl":
        raise ValueError("STL_GA 要求 config.mode='stl'")
    if config.ga_method not in {"none", "pcgrad", "ours"}:
        raise ValueError("ga_method 必须是 'none'、'pcgrad' 或 'ours'")
    seed_everything(config.seed)
    train_set, val_set, test_set = build_datasets(config.datasets[0], config)
    loader_args = {"batch_size": config.batch_size, "num_workers": config.num_workers}
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, **loader_args)
    test_loader = DataLoader(test_set, shuffle=False, **loader_args)
    model = build_model(
        config.model_name, train_set.values.shape[1], train_set.seq_len,
        train_set.pred_len, config.hidden_dims, config.dropout,
    )
    device = resolve_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history = {"train_loss": [], "valid_loss": [], "conflict_ratio": []}
    global_step = 0

    epoch_progress = tqdm(
        range(config.epochs), desc=f"STL GA ({config.ga_method}) | seed={config.seed}",
        unit="epoch", leave=True,
    )
    for epoch_index in epoch_progress:
        model.train()
        epoch_train_losses = []
        step_cosines = []
        for step_index, (batch_x, batch_y) in enumerate(train_loader, start=1):
            global_step += 1
            should_log_memory = (
                config.memory_log_interval > 0
                and (global_step - 1) % config.memory_log_interval == 0
            )
            if should_log_memory:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                log_cuda_memory(
                    f"STL GA epoch={epoch_index + 1} step={step_index}: 样本梯度计算前",
                    device,
                )
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            sample_grads, train_loss = compute_per_sample_grads(
                model, criterion, batch_x, batch_y,
            )
            if should_log_memory:
                log_cuda_memory(
                    f"STL GA epoch={epoch_index + 1} step={step_index}: 样本梯度计算后",
                    device,
                )
            step_cosines.append(mean_cosine_to_others(sample_grads))
            update = align_gradients(
                sample_grads, config.ga_method, config.ours_k, config.ours_r,
            )
            if should_log_memory:
                log_cuda_memory(
                    f"STL GA epoch={epoch_index + 1} step={step_index}: {config.ga_method} 梯度对齐后",
                    device,
                )
            optimizer.zero_grad(set_to_none=True)
            set_flat_gradients(model, update)
            optimizer.step()
            epoch_train_losses.append(float(train_loss.item()))
            if should_log_memory:
                log_cuda_memory(
                    f"STL GA epoch={epoch_index + 1} step={step_index}: optimizer 更新后",
                    device,
                )

        history["train_loss"].append(sum(epoch_train_losses) / len(epoch_train_losses))
        val_loss = evaluate(model, val_loader, device)
        epoch_progress.set_postfix(val_loss=f"{val_loss:.6f}")
        history["valid_loss"].append(val_loss)
        history["conflict_ratio"].append(conflict_ratio(step_cosines))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    metrics = evaluate_metrics(model, test_loader, device)
    return {"test_mse": metrics["mse"], "test_mae": metrics["mae"],
            "epochs_trained": len(history["valid_loss"]), "history": history}


def MTL_baseline(config: Config) -> dict:
    """运行 MTL 联合损失 baseline；输入多任务实验配置，输出逐任务测试指标和训练历史。"""
    if config.mode != "mtl":
        raise ValueError("MTL_baseline 要求 config.mode='mtl'")
    if len(config.datasets) < 2:
        raise ValueError("MTL_baseline 至少需要两个不同任务")
    seed_everything(config.seed)
    train_loaders = {}
    val_loaders = {}
    test_loaders = {}
    input_dims = set()
    loader_args = {"batch_size": config.batch_size, "num_workers": config.num_workers}
    for name in config.datasets:
        train_set, val_set, test_set = build_datasets(name, config)
        input_dims.add(train_set.values.shape[1])
        train_loaders[name] = DataLoader(train_set, shuffle=True, **loader_args)
        val_loaders[name] = DataLoader(val_set, shuffle=False, **loader_args)
        test_loaders[name] = DataLoader(test_set, shuffle=False, **loader_args)
    if len(input_dims) != 1:
        raise ValueError("共享模型要求所有任务具有相同的特征数")
    if any(len(loader) == 0 for loader in (*train_loaders.values(), *val_loaders.values())):
        raise ValueError("多任务训练与验证 loader 不能有空任务")
    model = build_model(
        config.model_name, input_dims.pop(), config.seq_len, config.pred_len,
        config.hidden_dims, config.dropout,
    )
    device = resolve_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    steps_per_epoch = max(len(loader) for loader in train_loaders.values())
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history = {"train_loss": [], "valid_loss": [], "conflict_ratio": []}
    global_step = 0

    epoch_progress = tqdm(
        range(config.epochs), desc=f"MTL baseline | seed={config.seed}",
        unit="epoch", leave=True,
    )
    for epoch_index in epoch_progress:
        model.train()
        iterators = {name: iter(loader) for name, loader in train_loaders.items()}
        epoch_train_losses = []
        step_cosines = []
        for step_index in range(1, steps_per_epoch + 1):
            global_step += 1
            should_log_memory = (
                config.memory_log_interval > 0
                and (global_step - 1) % config.memory_log_interval == 0
            )
            if should_log_memory:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                log_cuda_memory(
                    f"MTL baseline epoch={epoch_index + 1} step={step_index}: 任务梯度计算前",
                    device,
                )
            task_losses = []
            task_gradients = []
            for name, loader in train_loaders.items():
                try:
                    batch_x, batch_y = next(iterators[name])
                except StopIteration:
                    iterators[name] = iter(loader)
                    batch_x, batch_y = next(iterators[name])
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                prediction = resize_horizon(model(batch_x), batch_y.shape[1])
                task_loss = criterion(prediction, batch_y)
                gradients = torch.autograd.grad(
                    task_loss, parameters, retain_graph=True, allow_unused=True,
                )
                flat = torch.cat([
                    (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
                    for parameter, gradient in zip(parameters, gradients)
                ])
                task_losses.append(task_loss)
                task_gradients.append(flat)

            if should_log_memory:
                log_cuda_memory(
                    f"MTL baseline epoch={epoch_index + 1} step={step_index}: 任务梯度计算后",
                    device,
                )
            step_cosines.append(mean_cosine_to_others(torch.stack(task_gradients)))
            combined_loss = torch.stack(task_losses).mean()
            optimizer.zero_grad(set_to_none=True)
            combined_loss.backward()
            optimizer.step()
            epoch_train_losses.append(float(combined_loss.detach().item()))
            if should_log_memory:
                log_cuda_memory(
                    f"MTL baseline epoch={epoch_index + 1} step={step_index}: optimizer 更新后",
                    device,
                )

        history["train_loss"].append(sum(epoch_train_losses) / len(epoch_train_losses))
        task_val_losses = [evaluate(model, loader, device) for loader in val_loaders.values()]
        val_loss = sum(task_val_losses) / len(task_val_losses)
        epoch_progress.set_postfix(val_loss=f"{val_loss:.6f}")
        history["valid_loss"].append(val_loss)
        history["conflict_ratio"].append(conflict_ratio(step_cosines))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    metrics = {
        name: evaluate_metrics(model, loader, device)
        for name, loader in test_loaders.items()
    }
    return {"test_mse": {name: item["mse"] for name, item in metrics.items()},
            "test_mae": {name: item["mae"] for name, item in metrics.items()},
            "epochs_trained": len(history["valid_loss"]), "history": history}


def MTL_GA(config: Config) -> dict:
    """运行 MTL 任务梯度对齐训练；输入含 ga_method 的实验配置，输出逐任务测试指标和训练历史。"""
    if config.mode != "mtl":
        raise ValueError("MTL_GA 要求 config.mode='mtl'")
    if len(config.datasets) < 2:
        raise ValueError("MTL_GA 至少需要两个不同任务")
    if config.ga_method not in {"none", "pcgrad", "ours"}:
        raise ValueError("ga_method 必须是 'none'、'pcgrad' 或 'ours'")
    seed_everything(config.seed)
    train_loaders = {}
    val_loaders = {}
    test_loaders = {}
    input_dims = set()
    loader_args = {"batch_size": config.batch_size, "num_workers": config.num_workers}
    for name in config.datasets:
        train_set, val_set, test_set = build_datasets(name, config)
        input_dims.add(train_set.values.shape[1])
        train_loaders[name] = DataLoader(train_set, shuffle=True, **loader_args)
        val_loaders[name] = DataLoader(val_set, shuffle=False, **loader_args)
        test_loaders[name] = DataLoader(test_set, shuffle=False, **loader_args)
    if len(input_dims) != 1:
        raise ValueError("共享模型要求所有任务具有相同的特征数")
    if any(len(loader) == 0 for loader in (*train_loaders.values(), *val_loaders.values())):
        raise ValueError("多任务训练与验证 loader 不能有空任务")
    model = build_model(
        config.model_name, input_dims.pop(), config.seq_len, config.pred_len,
        config.hidden_dims, config.dropout,
    )
    device = resolve_device(config.device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    criterion = nn.MSELoss()
    steps_per_epoch = max(len(loader) for loader in train_loaders.values())
    best_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    stale_epochs = 0
    history = {"train_loss": [], "valid_loss": [], "conflict_ratio": []}
    global_step = 0

    epoch_progress = tqdm(
        range(config.epochs), desc=f"MTL GA ({config.ga_method}) | seed={config.seed}",
        unit="epoch", leave=True,
    )
    for epoch_index in epoch_progress:
        model.train()
        iterators = {name: iter(loader) for name, loader in train_loaders.items()}
        epoch_train_losses = []
        step_cosines = []
        for step_index in range(1, steps_per_epoch + 1):
            global_step += 1
            should_log_memory = (
                config.memory_log_interval > 0
                and (global_step - 1) % config.memory_log_interval == 0
            )
            if should_log_memory:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                log_cuda_memory(
                    f"MTL GA epoch={epoch_index + 1} step={step_index}: 任务梯度计算前",
                    device,
                )
            task_batches = []
            for name, loader in train_loaders.items():
                try:
                    batch_x, batch_y = next(iterators[name])
                except StopIteration:
                    iterators[name] = iter(loader)
                    batch_x, batch_y = next(iterators[name])
                task_batches.append((batch_x.to(device), batch_y.to(device)))
            task_losses, task_gradients = compute_task_grads(
                model, criterion, task_batches,
            )
            if should_log_memory:
                log_cuda_memory(
                    f"MTL GA epoch={epoch_index + 1} step={step_index}: 任务梯度计算后",
                    device,
                )
            step_cosines.append(mean_cosine_to_others(task_gradients))
            update = align_gradients(
                task_gradients, config.ga_method, config.ours_k, config.ours_r,
            )
            if should_log_memory:
                log_cuda_memory(
                    f"MTL GA epoch={epoch_index + 1} step={step_index}: {config.ga_method} 梯度对齐后",
                    device,
                )
            optimizer.zero_grad(set_to_none=True)
            set_flat_gradients(model, update)
            optimizer.step()
            epoch_train_losses.append(sum(task_losses) / len(task_losses))
            if should_log_memory:
                log_cuda_memory(
                    f"MTL GA epoch={epoch_index + 1} step={step_index}: optimizer 更新后",
                    device,
                )

        history["train_loss"].append(sum(epoch_train_losses) / len(epoch_train_losses))
        task_val_losses = [evaluate(model, loader, device) for loader in val_loaders.values()]
        val_loss = sum(task_val_losses) / len(task_val_losses)
        epoch_progress.set_postfix(val_loss=f"{val_loss:.6f}")
        history["valid_loss"].append(val_loss)
        history["conflict_ratio"].append(conflict_ratio(step_cosines))
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)
    metrics = {
        name: evaluate_metrics(model, loader, device)
        for name, loader in test_loaders.items()
    }
    return {"test_mse": {name: item["mse"] for name, item in metrics.items()},
            "test_mae": {name: item["mae"] for name, item in metrics.items()},
            "epochs_trained": len(history["valid_loss"]), "history": history}
