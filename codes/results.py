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
        dataset_lines.append(
            f"- **{item['dataset']}**：特征 `{features}`（{item['feature_count']} 个），"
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
    result_path.write_text(
        f"# 实验结果\n\n## Config\n\n```json\n{config_text}\n```\n\n"
        f"## 数据集\n\n{dataset_text}\n\n"
        f"## 重复运行\n\n{run_text}\n\n## Metrics\n\n{metric_text}\n",
        encoding="utf-8",
    )
    return result_path


def save_training_plots(
    results_dir: str | Path,
    history: dict | list[dict],
) -> tuple[Path, ...]:
    """保存损失和冲突曲线；输入单次历史或多次历史列表，输出三个 PNG 路径，多次运行时绘制均值及 ±1 标准差范围。"""
    result_dir = Path(results_dir)
    histories = [history] if isinstance(history, dict) else list(history)
    if not histories:
        raise ValueError("history 至少需要包含一组训练历史")
    plot_specs = (
        ("train_loss", "Train loss", "Step", "train_loss.png"),
        ("valid_loss", "Validation loss", "Epoch", "valid_loss.png"),
        ("conflict_ratio", "Conflict ratio", "Epoch", "conflict_ratio.png"),
    )
    paths = []
    for key, title, x_label, filename in plot_specs:
        figure, axis = plt.subplots(figsize=(7, 4))
        values_by_run = [item.get(key, []) for item in histories]
        max_length = max(map(len, values_by_run), default=0)
        values = np.full((len(histories), max_length), np.nan, dtype=float)
        for index, run_values in enumerate(values_by_run):
            values[index, :len(run_values)] = run_values
        steps = np.arange(1, max_length + 1)
        if len(histories) == 1:
            axis.plot(steps, values[0])
        else:
            mean = np.nanmean(values, axis=0)
            std = np.nanstd(values, axis=0, ddof=0)
            axis.plot(steps, mean, label="Mean")
            axis.fill_between(steps, mean - std, mean + std, alpha=0.2, label="±1 std")
            axis.legend()
        axis.set(title=title, xlabel=x_label, ylabel=key.replace("_", " "))
        axis.grid(alpha=0.25)
        figure.tight_layout()
        path = result_dir / filename
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)
    return tuple(paths)
