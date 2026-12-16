"""定义模型相关函数"""

from typing import Sequence

import torch
from torch import nn


class MLPForecaster(nn.Module):
    """将定长历史窗口映射为未来窗口；输入 [batch, seq_len, features]，输出 [batch, pred_len, features]。"""

    def __init__(self, input_dim: int, seq_len: int, pred_len: int,
                 hidden_dims: Sequence[int] = (256, 128), dropout: float = 0.1) -> None:
        """按输入特征数、历史/预测长度和隐藏层设置构造 MLP 预测器。"""
        super().__init__()
        if input_dim <= 0 or seq_len <= 0 or pred_len <= 0 or not hidden_dims:
            raise ValueError("input_dim、seq_len、pred_len 和 hidden_dims 必须为正且非空")
        layers = []
        width = seq_len * input_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(width, hidden_dim), nn.GELU(), nn.Dropout(dropout)))
            width = hidden_dim
        layers.append(nn.Linear(width, pred_len * input_dim))
        self.network = nn.Sequential(*layers)
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.seq_len = seq_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """预测未来多变量值；输入三维历史窗口，输出对应预测区间。"""
        batch_size = x.shape[0]
        if x.shape[1] != self.seq_len:
            x = torch.nn.functional.interpolate(
                x.transpose(1, 2), size=self.seq_len, mode="linear", align_corners=False,
            ).transpose(1, 2)
        prediction = self.network(x.reshape(batch_size, -1))
        return prediction.reshape(batch_size, self.pred_len, self.input_dim)


def resize_horizon(prediction: torch.Tensor, target_len: int) -> torch.Tensor:
    """将预测沿时间轴线性重采样；输入 [B, pred_len, C] 和目标长度，输出 [B, target_len, C]。"""
    if target_len <= 0:
        raise ValueError("target_len 必须为正数")
    if prediction.shape[1] == target_len:
        return prediction
    return torch.nn.functional.interpolate(
        prediction.transpose(1, 2), size=target_len, mode="linear", align_corners=False,
    ).transpose(1, 2)


def build_model(model_name: str, input_dim: int, seq_len: int, pred_len: int,
                hidden_dims: Sequence[int], dropout: float) -> nn.Module:
    """按名称构建预测模型；输入模型名与结构参数，输出对应的 PyTorch 模型。"""
    if model_name == "mlp":
        return MLPForecaster(input_dim, seq_len, pred_len, hidden_dims, dropout)
    raise ValueError(f"当前不支持模型：{model_name}")
