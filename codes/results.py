"""结果相关函数：创建实验结果目录、Markdown 汇总与训练曲线图。"""

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import Config


def create_results_dir(results_root: str | Path = "./results") -> Path:
    """创建按当前时间命名的结果目录；输入结果根目录，输出唯一目录路径。"""
    root = Path(results_root)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_dir = root / timestamp
    suffix = 1
    while result_dir.exists():
        result_dir = root / f"{timestamp}_{suffix}"
        suffix += 1
    result_dir.mkdir()
    return result_dir


def _format_metric_value(value: object) -> str:
    """格式化普通指标或均值/标准差汇总；输入数值或嵌套指标字典，输出适合 Markdown 阅读的字符串。"""
    if isinstance(value, dict):
        if set(value) == {"mean", "std"} and not isinstance(value["mean"], dict):
            return f"{value['mean']:.6g} ± {value['std']:.6g}"
        return "; ".join(
            f"{name}: {_format_metric_value(item)}" for name, item in value.items()
        )
    return json.dumps(value, ensure_ascii=False)


def write_results_markdown(
    results_dir: str | Path,
    config: Config,
    metrics: dict,
    dataset_info: list[dict] | None = None,
    run_seeds: list[int] | None = None,
) -> Path:
    """写入配置、数据集信息和指标；输入结果目录、配置、指标、数据元信息及实际 seeds，输出 results.md 路径。"""
    result_path = Path(results_dir) / "results.md"
    config_text = json.dumps(asdict(config), ensure_ascii=False, indent=2)
    metric_text = "\n".join(
        f"- **{name}**: {_format_metric_value(value)}"
        for name, value in metrics.items()
    )
    dataset_lines = []
    for item in dataset_info or []:
        counts = item["window_counts"]
        features = ", ".join(item["features"])
        frequency = item.get("frequency", "未标注")
        dataset_lines.append(
            f"- **{item['dataset']}**：频率 {frequency}；特征 `{features}`（{item['feature_count']} 个），"
            f"采样点 {item['time_points']}；窗口 `(seq_len={item['seq_len']}, "
            f"pred_len={item['pred_len']})`；train/validation/test 窗口数 "
            f"{counts['train']}/{counts['validation']}/{counts['test']}，"
            f"总计 {item['total_windows']}。"
        )
    seeds = run_seeds or [config.seed]
    run_text = (
        f"- **实验次数**：{len(seeds)}\n- **Seeds**：`{seeds}`"
        + ("\n- **统计方式**：均值 ± 总体标准差（ddof=0）" if len(seeds) > 1 else "")
    )
    dataset_text = "\n".join(dataset_lines) or "未提供数据集元信息。"
    content = (
        f"# 实验结果\n\n## Config\n\n```json\n{config_text}\n```\n\n"
        f"## 数据集\n\n{dataset_text}\n\n"
        f"## 重复运行\n\n{run_text}\n\n"
        f"每个 seed 的原始 `test_mse` 和 `test_mae` 保存在 `metrics.npz`，"
        f"可用 NumPy 的 `np.load(..., allow_pickle=False)` 读取。\n\n"
        f"## Metrics\n\n{metric_text}\n"
    )
    result_path.write_text(content, encoding="utf-8")
    return result_path


def save_run_metrics_npz(
    results_dir: str | Path,
    run_results: list[dict],
    run_seeds: list[int],
    task_names: list[str] | tuple[str, ...],
) -> Path:
    """保存组内各次运行的原始测试指标。

    输入：STL 的标量指标或 MTL 的逐任务指标、R 个 seed 和有序任务名。
    输出：`metrics.npz` 路径；seed 数组形状为 [R]，指标数组为 [R, 任务数]，无需 pickle 即可读取。
    """
    if not run_results or len(run_results) != len(run_seeds):
        raise ValueError("run_results 与 run_seeds 必须非空且长度一致")
    if not task_names:
        raise ValueError("task_names 不能为空")

    metric_arrays = {}
    for metric_name in ("test_mse", "test_mae"):
        rows = []
        for result in run_results:
            values = result[metric_name]
            if isinstance(values, dict):
                if set(values) != set(task_names):
                    raise ValueError(f"{metric_name} 的任务名称与 task_names 不一致")
                rows.append([values[name] for name in task_names])
            elif len(task_names) == 1:
                rows.append([values])
            else:
                raise ValueError(f"多任务 {metric_name} 必须按任务名提供指标")
        array = np.asarray(rows, dtype=np.float64)
        expected_shape = (len(run_results), len(task_names))
        if array.shape != expected_shape or not np.isfinite(array).all():
            raise ValueError(f"{metric_name} 必须是有限数值")
        metric_arrays[metric_name] = array

    path = Path(results_dir) / "metrics.npz"
    np.savez_compressed(
        path,
        seeds=np.asarray(run_seeds, dtype=np.int64),
        task_names=np.asarray(task_names, dtype=str),
        test_mse=metric_arrays["test_mse"],
        test_mae=metric_arrays["test_mae"],
    )
    return path


def save_training_plots(
    results_dir: str | Path,
    history: dict | list[dict],
) -> tuple[Path, ...]:
    """保存按 epoch 对齐的损失图和冲突图；输入单次或多次训练历史，输出两个 PNG 路径，多次运行时显示均值及 ±1 标准差范围。"""
    result_dir = Path(results_dir)
    histories = [history] if isinstance(history, dict) else list(history)
    if not histories:
        raise ValueError("history 至少需要包含一组训练历史")

    figure, axis = plt.subplots(figsize=(7, 4))
    for key, label, color in (
        ("train_loss", "Train loss (epoch mean)", "tab:blue"),
        ("valid_loss", "Validation loss", "tab:orange"),
    ):
        values_by_run = [item.get(key, []) for item in histories]
        max_length = max(map(len, values_by_run), default=0)
        epochs = np.arange(1, max_length + 1)
        values = np.full((len(histories), max_length), np.nan, dtype=float)
        for index, run_values in enumerate(values_by_run):
            values[index, :len(run_values)] = run_values
        if len(histories) == 1:
            axis.plot(epochs, values[0], label=label, color=color)
        else:
            mean = np.nanmean(values, axis=0)
            std = np.nanstd(values, axis=0, ddof=0)
            axis.plot(epochs, mean, label=label, color=color)
            axis.fill_between(epochs, mean - std, mean + std, color=color, alpha=0.2)
    axis.set(title="Training and validation loss", xlabel="Epoch", ylabel="Loss")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    loss_path = result_dir / "loss.png"
    figure.savefig(loss_path, dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    values_by_run = [item.get("conflict_ratio", []) for item in histories]
    max_length = max(map(len, values_by_run), default=0)
    epochs = np.arange(1, max_length + 1)
    values = np.full((len(histories), max_length), np.nan, dtype=float)
    for index, run_values in enumerate(values_by_run):
        values[index, :len(run_values)] = run_values
    if len(histories) == 1:
        axis.plot(epochs, values[0])
    else:
        mean = np.nanmean(values, axis=0)
        std = np.nanstd(values, axis=0, ddof=0)
        axis.plot(epochs, mean, label="Mean")
        axis.fill_between(epochs, mean - std, mean + std, alpha=0.2, label="±1 std")
        axis.legend()
    axis.set(title="Conflict ratio", xlabel="Epoch", ylabel="Conflict ratio")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    conflict_path = result_dir / "conflict_ratio.png"
    figure.savefig(conflict_path, dpi=150)
    plt.close(figure)
    return loss_path, conflict_path
