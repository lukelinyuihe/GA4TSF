# 实验结果

## Config

```json
{
  "mode": "mtl",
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
- **ETTh2**：特征 `HUFL, HULL, MUFL, MULL, LUFL, LULL, OT`（7 个），采样点 17420；窗口 `(seq_len=96, pred_len=96)`；train/validation/test 窗口数 12003/1646/3390，总计 17039。

## 重复运行

- **实验次数**：20
- **Seeds**：`[2026, 2027, 2028, 2029, 2030, 2031, 2032, 2033, 2034, 2035, 2036, 2037, 2038, 2039, 2040, 2041, 2042, 2043, 2044, 2045]`
- **统计方式**：均值 ± 总体标准差（ddof=0）

## Metrics

- **test_mse**: ETTh1: 0.568751 ± 0.0119689; ETTh2: 0.292223 ± 0.0199968
- **test_mae**: ETTh1: 0.550546 ± 0.00678822; ETTh2: 0.401654 ± 0.0162999
- **epochs_trained**: 10 ± 2.96648
