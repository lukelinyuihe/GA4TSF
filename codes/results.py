"""结果相关函数：创建实验结果目录、Markdown 汇总与训练曲线图。"""

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import matplotlib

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


def write_results_markdown(results_dir: str | Path, config: Config, metrics: dict) -> Path:
    """写入配置和指定测试指标；输入结果目录、实验配置及指标字典，输出 results.md 路径。"""
    result_path = Path(results_dir) / "results.md"
    config_text = json.dumps(asdict(config), ensure_ascii=False, indent=2)
    metric_text = "\n".join(
        f"- **{name}**: `{json.dumps(value, ensure_ascii=False)}`"
        for name, value in metrics.items()
    )
    result_path.write_text(
        f"# 实验结果\n\n## Config\n\n```json\n{config_text}\n```\n\n"
        f"## Metrics\n\n{metric_text}\n",
        encoding="utf-8",
    )
    return result_path


def save_training_plots(results_dir: str | Path, history: dict) -> tuple[Path, ...]:
    """保存训练损失、验证损失和冲突比例图；输入结果目录与三条历史序列，输出三个 PNG 路径。"""
    result_dir = Path(results_dir)
    plot_specs = (
        ("train_loss", "Train loss", "Step", "train_loss.png"),
        ("valid_loss", "Validation loss", "Epoch", "valid_loss.png"),
        ("conflict_ratio", "Conflict ratio", "Epoch", "conflict_ratio.png"),
    )
    paths = []
    for key, title, x_label, filename in plot_specs:
        values = history.get(key, [])
        figure, axis = plt.subplots(figsize=(7, 4))
        axis.plot(range(1, len(values) + 1), values)
        axis.set(title=title, xlabel=x_label, ylabel=key.replace("_", " "))
        axis.grid(alpha=0.25)
        figure.tight_layout()
        path = result_dir / filename
        figure.savefig(path, dpi=150)
        plt.close(figure)
        paths.append(path)
    return tuple(paths)
