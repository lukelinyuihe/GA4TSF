"""实验统一入口：运行本文件即可开始训练与评估"""

from config import get_config, validate_config
from train import MTL_baseline, STL_baseline


def run_experiment() -> dict:
    """
    跑实验；输入无，输出可打印的结果字典
    """
    config = get_config()
    if config.mode == "stl":
        return STL_baseline(config)
    return MTL_baseline(config)


if __name__ == "__main__":
    print(run_experiment())
