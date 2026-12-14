"""梯度对齐方法：PCGrad 冲突投影与多任务训练循环。"""

from copy import deepcopy
from typing import Dict, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader

from config import Config
from model import resize_horizon
from train import evaluate, resolve_device


def pcgrad_step(model: nn.Module, optimizer: torch.optim.Optimizer,
                task_losses: Sequence[torch.Tensor]) -> None:
    """用 PCGrad 更新共享模型；输入模型、优化器及各任务标量损失，输出为原地参数更新。"""
    if not task_losses:
        raise ValueError("task_losses 不能为空")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    flat_task_grads = []
    for task_index, loss in enumerate(task_losses):
        grads = torch.autograd.grad(
            loss, parameters, retain_graph=task_index < len(task_losses) - 1,
            allow_unused=True,
        )
        flat_task_grads.append(torch.cat([
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for parameter, gradient in zip(parameters, grads)
        ]))

    projected = []
    for task_index, gradient in enumerate(flat_task_grads):
        adjusted = gradient.clone()
        order = torch.randperm(len(flat_task_grads)).tolist()
        for other_index in order:
            if other_index == task_index:
                continue
            other = flat_task_grads[other_index]
            dot = torch.dot(adjusted, other)
            if dot < 0:
                adjusted = adjusted - dot / (torch.dot(other, other) + 1e-12) * other
        projected.append(adjusted)

    optimizer.zero_grad(set_to_none=True)
    combined = torch.stack(projected).mean(dim=0)
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = combined[offset:offset + count].view_as(parameter).clone()
        offset += count
    optimizer.step()


def train_multitask(model: nn.Module, train_loaders: Dict[str, DataLoader],
                    val_loaders: Dict[str, DataLoader], config: Config) -> dict:
    """使用 PCGrad 联合训练多个 ETT 任务；输入共享模型和按任务命名的 loader，输出最优验证损失、轮数和权重。"""
    if not train_loaders or set(train_loaders) != set(val_loaders):
        raise ValueError("train_loaders 与 val_loaders 必须包含相同的非空任务集合")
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
    steps_per_epoch = max(len(loader) for loader in train_loaders.values())

    for _epoch in range(config.epochs):
        model.train()
        iterators = {name: iter(loader) for name, loader in train_loaders.items()}
        for _step in range(steps_per_epoch):
            losses = []
            for name, loader in train_loaders.items():
                try:
                    batch_x, batch_y = next(iterators[name])
                except StopIteration:
                    iterators[name] = iter(loader)
                    batch_x, batch_y = next(iterators[name])
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                losses.append(criterion(resize_horizon(model(batch_x), batch_y.shape[1]), batch_y))
            pcgrad_step(model, optimizer, losses)

        validation = [evaluate(model, loader, device) for loader in val_loaders.values()]
        val_loss = sum(validation) / len(validation)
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
