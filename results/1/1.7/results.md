# 实验结果

## Config

```json
{
  "mode": "mtl",
  "model_name": "mlp",
  "training_method": "ga",
  "ga_method": "pcgrad",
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

## Metrics

- **test_mse**: `{"ETTh1": 0.5662553818042668, "ETTh2": 0.30781180886409143}`
- **test_mae**: `{"ETTh1": 0.5443018523574059, "ETTh2": 0.4225630157230644}`
- **epochs_trained**: `8`
