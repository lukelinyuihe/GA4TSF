"""实验统一入口：按配置运行单次实验或参数组合实验。"""

from copy import deepcopy
from dataclasses import asdict, fields
from itertools import product
from math import prod
from typing import Dict, Optional

import numpy as np

from config import (EXPERIMENT_REPETITIONS, MULTIPLE_CONFIG, RUN_TYPE, Config,
                    get_config, validate_config,
                    validate_experiment_repetitions)
from data import describe_dataset
from results import (create_results_dir, save_run_metrics_npz, save_training_plots,
                     write_results_markdown)
from train import MTL_GA, MTL_baseline, STL_GA, STL_baseline


def _run_one_seed(config: Config) -> dict:
    """运行一个 seed 的训练；输入单次运行配置，输出测试指标和训练历史，不创建结果文件。"""
    if config.mode == "stl":
        result = STL_baseline(config) if config.training_method == "baseline" else STL_GA(config)
    else:
        result = MTL_baseline(config) if config.training_method == "baseline" else MTL_GA(config)
    return result


def _summarize_values(values: list) -> dict:
    """递归汇总多次运行的标量或逐任务指标；输入结构相同的数值列表，输出均值和总体标准差。"""
    if not values:
        raise ValueError("汇总输入不能为空")
    if isinstance(values[0], dict):
        keys = set(values[0])
        if any(not isinstance(item, dict) or set(item) != keys for item in values):
            raise ValueError("多次运行的指标字典结构必须相同")
        return {
            key: _summarize_values([item[key] for item in values])
            for key in values[0]
        }

    numeric = np.asarray(values, dtype=float)
    if numeric.ndim != 1 or not np.isfinite(numeric).all():
        raise ValueError("汇总输入必须是一维有限数值")
    return {"mean": float(numeric.mean()), "std": float(numeric.std(ddof=0))}


def run_single(config: Optional[Config] = None) -> dict:
    """运行并汇总一组实验设置；输入可选 Config，按 EXPERIMENT_REPETITIONS 使用连续 seeds，输出一份指标、图表和结果目录。"""
    if config is None:
        config = get_config()
    else:
        validate_config(config)
        validate_experiment_repetitions(EXPERIMENT_REPETITIONS)

    run_seeds = [config.seed + index for index in range(EXPERIMENT_REPETITIONS)]
    run_results = []
    for index, seed in enumerate(run_seeds, start=1):
        trial_config = deepcopy(config)
        trial_config.seed = seed
        setting = asdict(trial_config)
        setting["EXPERIMENT_REPETITIONS"] = len(run_seeds)
        print(f"[单次运行 {index}/{len(run_seeds)}] 完整设置={setting}")
        run_results.append(_run_one_seed(trial_config))

    metric_names = ("test_mse", "test_mae", "epochs_trained")
    if len(run_results) == 1:
        metrics = {name: run_results[0][name] for name in metric_names}
    else:
        metrics = {
            name: _summarize_values([item[name] for item in run_results])
            for name in metric_names
        }

    used_datasets = config.datasets[:1] if config.mode == "stl" else config.datasets
    dataset_info = [describe_dataset(name, config) for name in used_datasets]
    histories = [item["history"] for item in run_results]

    results_dir = create_results_dir()
    write_results_markdown(results_dir, config, metrics, dataset_info, run_seeds)
    task_names = used_datasets
    metrics_path = save_run_metrics_npz(results_dir, run_results, run_seeds, task_names)
    save_training_plots(results_dir, histories[0] if len(histories) == 1 else histories)
    output = dict(metrics)
    output["history"] = histories[0] if len(histories) == 1 else histories
    output["dataset_info"] = dataset_info
    output["run_seeds"] = run_seeds
    output["results_dir"] = str(results_dir)
    output["metrics_path"] = str(metrics_path)
    return output


def run_multiple(parameter_grid: Optional[Dict[str, list | tuple]] = None) -> list[dict]:
    """笛卡尔积遍历配置参数并逐个调用 run_single；输入参数名到候选值列表/元组的映射（省略时用 config.py），输出含 sweep_parameters 的结果列表。"""
    grid = MULTIPLE_CONFIG if parameter_grid is None else parameter_grid
    if not grid:
        raise ValueError("批量实验参数组合不能为空")

    config_fields = {item.name for item in fields(Config)}
    if "seed" in grid:
        raise ValueError("seed 由 config.py 的 seed 和 EXPERIMENT_REPETITIONS 自动生成，不要放入 MULTIPLE_CONFIG")
    unknown_keys = set(grid) - config_fields
    if unknown_keys:
        raise ValueError(f"未知的 Config 参数：{sorted(unknown_keys)}")
    for name, values in grid.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, (list, tuple)) or not values:
            raise ValueError(f"{name} 的候选值必须是非空 list 或 tuple")

    base_config = get_config()
    names = tuple(grid)
    total = prod(len(grid[name]) for name in names)
    results = []
    for index, values in enumerate(product(*(grid[name] for name in names)), start=1):
        config = deepcopy(base_config)
        parameters = dict(zip(names, values))
        for name, value in parameters.items():
            setattr(config, name, value)
        print(f"[{index}/{total}] 实验参数：{parameters}")
        result = run_single(config)
        result["sweep_parameters"] = parameters
        results.append(result)
        print(
            f"[{index}/{total}] 完成：test_mse={result['test_mse']}，"
            f"test_mae={result['test_mae']}，epochs_trained={result['epochs_trained']}，"
            f"results_dir={result['results_dir']}"
        )
    return results


if __name__ == "__main__":
    if RUN_TYPE == "single":
        result = run_single()
        print({key: result[key] for key in ("test_mse", "test_mae", "epochs_trained")})
    elif RUN_TYPE == "multiple":
        run_multiple()
    else:
        raise ValueError("RUN_TYPE 必须是 'single' 或 'multiple'")
