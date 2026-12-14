"""实验统一入口：通过 config.py 的 mode 和 datasets 选择 STL 或 PCGrad MTL。"""

from torch.utils.data import DataLoader

from config import get_config, validate_config
from data import build_datasets
from GA import train_multitask
from model import MLPForecaster
from train import evaluate, resolve_device, seed_everything, STL_baseline


def run_experiment() -> dict:
    """按 config.py 执行 STL 或多域 PCGrad 实验；输入无，输出可打印的实验结果字典。"""
    config = get_config()
    validate_config(config)
    if config.mode == "stl":
        return STL_baseline(config)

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
        raise ValueError("PCGrad 共享 MLP 要求所有任务具有相同的输入维数")
    model = MLPForecaster(
        input_dims.pop(), config.seq_len, config.pred_len,
        config.hidden_dims, config.dropout,
    )
    result = train_multitask(model, train_loaders, val_loaders, config)
    device = resolve_device(config.device)
    result["test_mse"] = {
        name: evaluate(model, loader, device) for name, loader in test_loaders.items()
    }
    result["tasks"] = list(config.datasets)
    result.pop("state_dict")
    return result


if __name__ == "__main__":
    print(run_experiment())
