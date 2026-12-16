"""实验统一入口：运行本文件即可开始训练与评估"""

from config import get_config
from train import MTL_GA, MTL_baseline, STL_GA, STL_baseline
from results import create_results_dir, save_training_plots, write_results_markdown


def run_experiment() -> dict:
    """
    跑实验并保存结果；输入无，输出包含测试指标和结果目录的字典。
    """
    config = get_config()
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


if __name__ == "__main__":
    result = run_experiment()
    print({key: result[key] for key in ("test_mse", "test_mae", "epochs_trained")})
