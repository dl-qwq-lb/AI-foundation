# 配置文件：超参数和路径设置
import os
from pathlib import Path

# 项目根目录
BASE_DIR = Path(__file__).parent

# 数据路径
DATA_DIR = BASE_DIR / "MNIST"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"


# 模型参数
MODEL_CONFIG = {
    "input_channels": 1,
    "c1_filters": 6,
    "c3_filters": 16,
    "f5_neurons": 120,
    "f6_neurons": 84,
    "output_classes": 10
}

# 训练参数
TRAIN_CONFIG = {
    "batch_size": 64,
    "learning_rate": 0.001,
    "num_epochs": 10,
    "optimizer": "Adam",
    "loss_function": "CrossEntropyLoss"
}

# 路径设置
MODEL_SAVE_PATH = BASE_DIR / "models" / "lenet5_mnist.pth"
RESULTS_DIR = BASE_DIR / "results"
LOG_DIR = RESULTS_DIR / "logs"
PLOT_DIR = RESULTS_DIR / "plots"

# 创建必要的目录
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
                 BASE_DIR / "models", RESULTS_DIR, LOG_DIR, PLOT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)