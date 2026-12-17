"""梯度处理相关函数：计算/统计梯度，并实现均值、PCGrad 与 ours 对齐。"""

import random
import math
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
    """按 PCGrad 随机顺序投影冲突梯度；输入 [梯度数, 参数总数]，输出不带计算图的投影梯度和。"""
    if gradients.ndim != 2 or gradients.shape[0] == 0:
        raise ValueError("gradients 必须是非空二维张量")
    # PCGrad 是一阶梯度更新，不需要对投影过程再求导；断开计算图，避免每步留下无用的高阶梯度记录。
    original = gradients.detach()
    projected = original.clone()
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


def ours(gradients: torch.Tensor, intransigence_bound: float,
         norm_bound: float, eps: float = 1e-12) -> torch.Tensor:
    """按约束优化对齐梯度；输入 [梯度数, 参数数]、intransigence 余弦上界 K∈[-1,1]、范数上界 R>0 和 eps>0，输出对齐梯度之和。

    每一行代表一个样本或任务梯度。逐对固定参考梯度 g_old，修改当前梯度 g_new，
    在 cos(g_new, 修改后梯度) <= K 且范数不超过 R 的条件下最大化 g_old 与修改后梯度的内积。
    多梯度按 PCGrad 的随机参考顺序逐个处理；只有一行时没有对齐对象，原样返回。
    输入先断开计算图，所有分支只输出梯度数值，不保留高阶梯度记录。
    """
    if gradients.ndim != 2 or gradients.shape[0] == 0 or gradients.shape[1] == 0:
        raise ValueError("gradients 必须是参数维度非空的二维张量")
    if not math.isfinite(intransigence_bound) or not -1.0 <= intransigence_bound <= 1.0:
        raise ValueError("intransigence_bound 必须是 [-1, 1] 内的有限数")
    if not math.isfinite(norm_bound) or norm_bound <= 0:
        raise ValueError("norm_bound 必须是正有限数")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps 必须是正有限数")
    fixed_gradients = gradients.detach()
    if gradients.shape[0] == 1:
        return fixed_gradients[0]

    aligned = fixed_gradients.clone()
    count = gradients.shape[0]
    for index in range(count):
        # 当前梯度依次对齐到随机顺序的其他原始梯度，避免参考梯度被前面的步骤改写。
        references = [item for item in range(count) if item != index]
        random.shuffle(references)
        for reference_index in references:
            fixed = fixed_gradients[reference_index].float()
            current = aligned[index].float()
            fixed_norm = torch.linalg.vector_norm(fixed)
            current_norm = torch.linalg.vector_norm(current)

            if fixed_norm.item() <= eps:
                if current_norm.item() > norm_bound:
                    aligned[index] = (norm_bound * current / current_norm).to(aligned.dtype)
                continue

            if current_norm.item() <= eps:
                direction = fixed / fixed_norm
            else:
                cosine = torch.dot(fixed, current) / (fixed_norm * current_norm + eps)
                if cosine.item() <= intransigence_bound:
                    direction = fixed / fixed_norm
                else:
                    current_unit = current / current_norm
                    projection = torch.dot(fixed, current_unit)
                    fixed_orthogonal = fixed - projection * current_unit
                    orthogonal_norm = torch.linalg.vector_norm(fixed_orthogonal)
                    # 按 cos <= K 的约束，边界方向沿 g_new 的分量是 +K；PDF 算法行的 -K 与式(5)不一致。
                    if orthogonal_norm.item() <= eps:
                        if current.numel() == 1:
                            direction = -current_unit
                        else:
                            basis = torch.zeros_like(current_unit)
                            basis[torch.argmin(current_unit.abs())] = 1.0
                            fixed_orthogonal = basis - torch.dot(basis, current_unit) * current_unit
                            direction = (
                                intransigence_bound * current_unit
                                + math.sqrt(max(1.0 - intransigence_bound ** 2, 0.0))
                                * fixed_orthogonal / torch.linalg.vector_norm(fixed_orthogonal)
                            )
                    else:
                        # 投影到余弦边界；正交分量朝向固定梯度，使其与修改后梯度的内积最大。
                        direction = (
                            intransigence_bound * current_unit
                            + math.sqrt(max(1.0 - intransigence_bound ** 2, 0.0))
                            * fixed_orthogonal / orthogonal_norm
                        )

            direction_norm = torch.linalg.vector_norm(direction)
            aligned[index] = (norm_bound * direction / direction_norm).to(aligned.dtype)
    return aligned.sum(dim=0)


def align_gradients(gradients: torch.Tensor, method: str,
                    ours_k: float = 0.0, ours_r: float = 1.0) -> torch.Tensor:
    """按配置合并展平梯度；输入梯度矩阵、方法名及 ours 的 K/R，输出用于更新的一维梯度。"""
    if method == "none":
        return average_gradients(gradients)
    if method == "pcgrad":
        return pcgrad(gradients)
    if method == "ours":
        return ours(gradients, ours_k, ours_r)
    raise ValueError("method 必须是 'none'、'pcgrad' 或 'ours'")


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
