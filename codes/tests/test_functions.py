"""各新增公开函数的轻量验证：不依赖真实 ETT 文件或长时间训练。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import run
from config import Config, get_config, validate_config
from data import ETTWindowDataset, build_datasets, load_ett_frame, split_boundaries
from GA import pcgrad_step, train_multitask
from model import MLPForecaster, resize_horizon
from train import (STL_baseline, evaluate, resolve_device, seed_everything,
                   train_single_task)


def make_frame(path: Path, rows: int = 240) -> None:
    """写入测试用 ETT CSV；输入目标路径与行数，输出 None 并在路径处生成 date/传感器列文件。"""
    frame = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=rows, freq="h"),
        "HUFL": np.sin(np.arange(rows) / 8),
        "HULL": np.cos(np.arange(rows) / 8),
        "OT": np.arange(rows, dtype=np.float32) / rows,
    })
    frame.to_csv(path, index=False)


class FunctionTests(unittest.TestCase):
    """覆盖每个新增函数的正常路径与关键边界行为。"""

    def setUp(self) -> None:
        """为每个测试创建独立临时目录和两份 ETT CSV；输入无，输出保存到实例字段。"""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        make_frame(self.root / "ETTh1.csv")
        make_frame(self.root / "ETTh2.csv", rows=260)
        self.config = Config(
            data_dir=str(self.root), datasets=("ETTh1",), seq_len=8, pred_len=4,
            hidden_dims=(16,), batch_size=16, epochs=2, patience=2,
            device="cpu",
        )

    def tearDown(self) -> None:
        """删除当前测试的临时目录；输入无，输出 None。"""
        self.temp.cleanup()

    def test_config_functions(self) -> None:
        """验证配置默认值与非法值；输入无，断言有效配置返回 None、非法配置抛出 ValueError。"""
        self.assertEqual(get_config().mode, "stl")
        self.assertIsNone(validate_config(self.config))
        with self.assertRaises(ValueError):
            validate_config(Config(mode="unknown"))
        with self.assertRaises(ValueError):
            validate_config(Config(task_windows={"ETTm1": (8, 4)}))

    def test_data_functions_and_dataset_methods(self) -> None:
        """验证 ETT 读取、时间切分、特征选择及滑窗方法；输入无，断言返回边界和张量形状正确。"""
        self.assertEqual(len(load_ett_frame("ETTh1", str(self.root))), 240)
        with self.assertRaises(FileNotFoundError):
            load_ett_frame("ETTm1", str(self.root))
        self.assertEqual(split_boundaries(100, 0.7, 0.1), ((0, 70), (70, 80), (80, 100)))
        train_set, val_set, test_set = build_datasets("ETTh1", self.config)
        self.assertGreater(len(train_set), 0)
        self.assertGreater(len(val_set), 0)
        self.assertGreater(len(test_set), 0)
        x, y = train_set[0]
        self.assertEqual(tuple(x.shape), (8, 3))
        self.assertEqual(tuple(y.shape), (4, 3))
        with self.assertRaises(IndexError):
            train_set[len(train_set)]
        target_only = Config(**{**self.config.__dict__, "features": "S"})
        self.assertEqual(build_datasets("ETTh1", target_only)[0][0][0].shape[-1], 1)
        variable_window = Config(**{**self.config.__dict__, "task_windows": {"ETTh1": (12, 6)}})
        self.assertEqual(tuple(build_datasets("ETTh1", variable_window)[0][0][0].shape), (12, 3))
        self.assertEqual(tuple(build_datasets("ETTh1", variable_window)[0][0][1].shape), (6, 3))
        direct = ETTWindowDataset(np.ones((40, 2), dtype=np.float32), 0, 40, 8, 4)
        self.assertEqual(len(direct), 29)

    def test_model_functions(self) -> None:
        """验证 MLP 前向和时间轴重采样；输入合成窗口，断言输出形状及非法长度错误。"""
        model = MLPForecaster(3, 8, 4, (16,), 0.0)
        prediction = model(torch.randn(2, 8, 3))
        self.assertEqual(tuple(prediction.shape), (2, 4, 3))
        self.assertEqual(tuple(model(torch.randn(2, 12, 3)).shape), (2, 4, 3))
        self.assertEqual(tuple(resize_horizon(prediction, 6).shape), (2, 6, 3))
        self.assertEqual(resize_horizon(prediction, 4).shape, prediction.shape)
        with self.assertRaises(ValueError):
            resize_horizon(prediction, 0)
        with self.assertRaises(ValueError):
            MLPForecaster(3, 8, 4, ())

    def test_train_helpers_and_single_task(self) -> None:
        """验证设备、随机种子、MSE 评估和 STL 训练；输入合成 ETT，断言指标有限且错误分支有效。"""
        self.assertEqual(resolve_device("cpu"), torch.device("cpu"))
        if torch.cuda.is_available():
            self.assertEqual(resolve_device("cuda"), torch.device("cuda"))
        else:
            with self.assertRaises(RuntimeError):
                resolve_device("cuda")
        seed_everything(17)
        first = torch.rand(1)
        seed_everything(17)
        self.assertTrue(torch.equal(first, torch.rand(1)))
        train_set, val_set, _ = build_datasets("ETTh1", self.config)
        train_loader = DataLoader(train_set, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_set, batch_size=16)
        model = MLPForecaster(3, 8, 4, (16,), 0.0)
        self.assertGreaterEqual(evaluate(model, val_loader, torch.device("cpu")), 0.0)
        result = train_single_task(model, train_loader, val_loader, self.config)
        self.assertEqual(result["epochs_trained"], 2)
        self.assertTrue(np.isfinite(result["best_val_loss"]))
        with self.assertRaises(ValueError):
            evaluate(model, DataLoader(TensorDataset(torch.empty(0, 8, 3), torch.empty(0, 4, 3))),
                     torch.device("cpu"))
        self.assertEqual(STL_baseline(self.config)["task"], "ETTh1")
        with self.assertRaises(ValueError):
            STL_baseline(Config(**{**self.config.__dict__, "mode": "mtl"}))

    def test_pcgrad_step_and_multitask_training(self) -> None:
        """验证 PCGrad 更新和多任务优化循环；输入合成梯度/loader，断言更新有限且结果有效。"""
        model = nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        x = torch.ones(4, 1)
        loss = (model(x) - 1).pow(2).mean()
        pcgrad_step(model, optimizer, [loss])
        self.assertTrue(torch.isfinite(model.weight).all())
        with self.assertRaises(ValueError):
            pcgrad_step(model, optimizer, [])

        data = TensorDataset(torch.randn(16, 8, 3), torch.randn(16, 4, 3))
        train_loaders = {"a": DataLoader(data, batch_size=8),
                         "b": DataLoader(data, batch_size=4)}
        val_loaders = {name: DataLoader(data, batch_size=8) for name in train_loaders}
        mtl_model = MLPForecaster(3, 8, 4, (8,), 0.0)
        result = train_multitask(mtl_model, train_loaders, val_loaders, self.config)
        self.assertGreaterEqual(result["best_val_loss"], 0.0)
        with self.assertRaises(ValueError):
            train_multitask(mtl_model, {}, {}, self.config)

    def test_run_experiment_stl_and_mtl_branches(self) -> None:
        """验证统一入口的两种模式；输入临时数据配置，断言 STL 结果及双任务 MTL 指标齐全。"""
        with patch.object(run, "get_config", return_value=self.config):
            self.assertEqual(run.run_experiment()["task"], "ETTh1")
        mtl_config = Config(**{
            **self.config.__dict__, "mode": "mtl", "datasets": ("ETTh1", "ETTh2"),
            "task_windows": {"ETTh1": (8, 4), "ETTh2": (12, 6)},
        })
        with patch.object(run, "get_config", return_value=mtl_config):
            result = run.run_experiment()
        self.assertEqual(result["tasks"], ["ETTh1", "ETTh2"])
        self.assertEqual(set(result["test_mse"]), {"ETTh1", "ETTh2"})


if __name__ == "__main__":
    unittest.main()
