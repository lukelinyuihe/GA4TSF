"""梯度处理相关函数：展平梯度、统计冲突比例并执行 PCGrad。"""

import random
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.func import functional_call, grad_and_value, vmap

from model import resize_horizon


def compute_per_sample_grads(model: nn.Module, criterion: nn.Module,
                              x_batch: torch.Tensor, y_batch: torch.Tensor) -> tuple:
    """计算 STL 每个样本的展平梯度；输入模型、损失函数和一个 batch，输出 [batch, 参数总数] 梯度及 batch 均值损失。"""
    parameters = {
        name: parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    buffers = dict(model.named_buffers())

    def sample_loss(params, x, y):
        """计算一个样本的预测损失；输入参数映射、历史窗口和标签，输出标量损失。"""
        state = {**params, **buffers}
        prediction = functional_call(model, state, (x.unsqueeze(0),))
        prediction = resize_horizon(prediction, y.shape[0])
        return criterion(prediction, y.unsqueeze(0))

    gradients, losses = vmap(
        grad_and_value(sample_loss), in_dims=(None, 0, 0), randomness="different",
    )(parameters, x_batch, y_batch)
    flat = torch.cat([
        gradients[name].reshape(x_batch.shape[0], -1) for name in parameters
    ], dim=1)
    return flat, losses.detach().mean()


def compute_task_grads(model: nn.Module, criterion: nn.Module,
                       task_batches: Sequence[tuple]) -> tuple:
    """计算 MTL 各任务的展平梯度；输入每任务一个 (x, y) batch，输出任务损失列表和 [任务数, 参数总数] 梯度。"""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    task_losses = []
    task_gradients = []
    for x_batch, y_batch in task_batches:
        prediction = resize_horizon(model(x_batch), y_batch.shape[1])
        loss = criterion(prediction, y_batch)
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        flat = torch.cat([
            (gradient if gradient is not None else torch.zeros_like(parameter)).reshape(-1)
            for parameter, gradient in zip(parameters, gradients)
        ])
        task_losses.append(float(loss.detach().item()))
        task_gradients.append(flat)
    if not task_gradients:
        raise ValueError("task_batches 不能为空")
    return task_losses, torch.stack(task_gradients)


def mean_cosine_to_others(gradients: torch.Tensor) -> float:
    """计算一步内梯度与其余梯度均值的平均余弦；输入 [梯度数, 参数总数]，输出一个余弦均值。"""
    if gradients.ndim != 2:
        raise ValueError("gradients 必须是二维张量")
    if gradients.shape[0] < 2:
        return 0.0
    total = gradients.sum(dim=0)
    similarities = []
    for index, gradient in enumerate(gradients):
        others_mean = (total - gradient) / (gradients.shape[0] - 1)
        similarities.append(F.cosine_similarity(
            gradient.float().unsqueeze(0), others_mean.float().unsqueeze(0), dim=1,
        )[0])
    return float(torch.stack(similarities).mean().item())


def conflict_ratio(step_cosines: Sequence[float]) -> float:
    """计算一个 epoch 内负余弦 step 的比例；输入每步的平均余弦序列，输出 0 到 1 的比例。"""
    if len(step_cosines) == 0:
        return 0.0
    return sum(cosine < 0 for cosine in step_cosines) / len(step_cosines)


def average_gradients(gradients: torch.Tensor) -> torch.Tensor:
    """平均多组展平梯度；输入 [梯度数, 参数总数]，输出一维均值梯度。"""
    if gradients.ndim != 2 or gradients.shape[0] == 0:
        raise ValueError("gradients 必须是非空二维张量")
    return gradients.mean(dim=0)


def pcgrad(gradients: torch.Tensor) -> torch.Tensor:
    """按 PCGrad 随机顺序投影冲突梯度；输入 [梯度数, 参数总数]，输出投影后梯度之和。"""
    if gradients.ndim != 2 or gradients.shape[0] == 0:
        raise ValueError("gradients 必须是非空二维张量")
    original = gradients
    projected = gradients.clone()
    orders = []
    for index in range(gradients.shape[0]):
        task_indices = list(range(gradients.shape[0]))
        random.shuffle(task_indices)
        orders.append(task_indices)
    orders = torch.tensor(orders, dtype=torch.long, device=gradients.device)
    for step in range(orders.shape[1]):
        references = original[orders[:, step]]
        dot = (projected.float() * references.float()).sum(dim=1, keepdim=True)
        reference_norm = references.float().square().sum(dim=1, keepdim=True)
        coefficient = dot.clamp(max=0) / (reference_norm + 1e-12)
        projected -= coefficient.to(projected.dtype) * references
    return projected.sum(dim=0)


def align_gradients(gradients: torch.Tensor, method: str) -> torch.Tensor:
    """按配置合并展平梯度；输入梯度矩阵与 none/pcgrad，输出用于更新的一维梯度。"""
    if method == "none":
        return average_gradients(gradients)
    if method == "pcgrad":
        return pcgrad(gradients)
    raise ValueError("method 必须是 'none' 或 'pcgrad'")


def set_flat_gradients(model: nn.Module, flat_gradient: torch.Tensor) -> None:
    """把一维梯度写入模型参数；输入模型及按参数顺序拼接的梯度，输出为原地设置的 parameter.grad。"""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    expected = sum(parameter.numel() for parameter in parameters)
    if flat_gradient.ndim != 1 or flat_gradient.numel() != expected:
        raise ValueError(f"flat_gradient 应为长度 {expected} 的一维张量")
    offset = 0
    for parameter in parameters:
        end = offset + parameter.numel()
        parameter.grad = flat_gradient[offset:end].view_as(parameter).clone()
        offset = end
