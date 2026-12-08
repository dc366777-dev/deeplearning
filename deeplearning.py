from pathlib import Path
import torch

# 项目根目录
ROOT_DIR = Path(__file__).resolve().parents[1]

# 数据集和模型
DATASET_NAME = "mohanty/PlantVillage"
DATASET_CONFIG = "default"

MODEL_NAME = "rodynaemad/plant-disease-dinov2-small"

# 设备自动选择
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 实验参数
BATCH_SIZE = 16
MAX_TEST_SAMPLES = None  # None 表示使用完整测试集

# 置信度阈值
CONFIDENCE_THRESHOLD = 0.50

# 结果保存目录
RESULT_DIR = ROOT_DIR / "results"
FIGURE_DIR = RESULT_DIR / "figures"
REPORT_DIR = RESULT_DIR / "reports"
PREDICTION_DIR = RESULT_DIR / "predictions"

for folder in [
    FIGURE_DIR,
    REPORT_DIR,
    PREDICTION_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

print("当前运行设备:", DEVICE)