"""实验统一入口：通过 config.py 的 mode 和 datasets 选择 STL 或普通联合训练 MTL。"""

from config import get_config, validate_config
from train import MTL_baseline, STL_baseline


def run_experiment() -> dict:
    """按 config.py 执行 STL 或多任务联合损失 baseline；输入无，输出可打印的结果字典。"""
    config = get_config()
    validate_config(config)
    if config.mode == "stl":
        return STL_baseline(config)
    return MTL_baseline(config)


if __name__ == "__main__":
    print(run_experiment())
