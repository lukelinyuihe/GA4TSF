# 实验结果

## Config

```json
{
  "mode": "stl",
  "model_name": "mlp",
  "training_method": "baseline",
  "ga_method": "none",
  "ours_k": 0.0,
  "ours_r": 1.0,
  "data_dir": "./dataset",
  "datasets": [
    "ETTh1",
    "ETTh2"
  ],
  "task_windows": {},
  "features": "M",
  "target": "OT",
  "seq_len": 96,
  "pred_len": 96,
  "hidden_dims": [
    64,
    32
  ],
  "dropout": 0.1,
  "batch_size": 8,
  "epochs": 50,
  "patience": 5,
  "learning_rate": 0.001,
  "weight_decay": 0.0,
  "train_ratio": 0.7,
  "val_ratio": 0.1,
  "seed": 2026,
  "num_workers": 0,
  "memory_log_interval": 0,
  "device": "auto"
}
```

## 数据集

- **ETTh1**：特征 `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`（7 个），采样点 17420；窗口 `(seq_len=96, pred_len=96)`；train/validation/test 窗口数 12003/1646/3390，总计 17039。

## 重复运行

- **实验次数**：20
- **Seeds**：`[2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034, 2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042, 2043, 2044, 2045]`
- **统计方式**：均值 ± 总体标准差（ddof=0）

## Metrics

- **test_mse**: 0.59849 ± 0.0174449
- **test_mae**: 0.563441 ± 0.0090258
- **epochs_trained**: 8.8 ± 2.63818
