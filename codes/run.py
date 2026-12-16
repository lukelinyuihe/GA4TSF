"""实验统一入口：按配置运行单次实验或参数组合实验。"""

from copy import deepcopy
from dataclasses import fields
from itertools import product
from math import prod
from typing import Dict, Optional

from config import (MULTIPLE_CONFIG, RUN_TYPE, Config, get_config,
                    validate_config)
from results import create_results_dir, save_training_plots, write_results_markdown
from train import MTL_GA, MTL_baseline, STL_GA, STL_baseline


def run_single(config: Optional[Config] = None) -> dict:
    """运行并保存一个实验；输入可选 Config（省略时读取 config.py），输出含指标、历史和结果目录的字典。"""
    if config is None:
        config = get_config()
    else:
        validate_config(config)

    if config.mode == "stl":
        result = STL_baseline(config) if config.training_method == "baseline" else STL_GA(config)
    else:
        result = MTL_baseline(config) if config.training_method == "baseline" else MTL_GA(config)

    results_dir = create_results_dir()
    metrics = {key: result[key] for key in ("test_mse", "test_mae", "epochs_trained")}
    write_results_markdown(results_dir, config, metrics)
    save_training_plots(results_dir, result["history"])
    result["results_dir"] = str(results_dir)
    return result


def run_multiple(parameter_grid: Optional[Dict[str, list | tuple]] = None) -> list[dict]:
    """笛卡尔积遍历配置参数并逐个调用 run_single；输入参数名到候选值列表/元组的映射（省略时用 config.py），输出含 sweep_parameters 的结果列表。"""
    grid = MULTIPLE_CONFIG if parameter_grid is None else parameter_grid
    if not grid:
        raise ValueError("批量实验参数组合不能为空")

    config_fields = {item.name for item in fields(Config)}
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
