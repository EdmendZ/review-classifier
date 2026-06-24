"""
全局配置文件

定义项目中所有模块共用的路径和训练超参数。
所有路径均相对于项目根目录（即本文件的父目录的父目录）。
"""

from pathlib import Path

# ========== 路径参数 ==========
# 项目根目录：src/config.py → src/ → 项目根目录
ROOT_DIR = Path(__file__).parents[1]

DATA_DIR = ROOT_DIR / "data"        # 数据目录：存放原始数据和预处理后的数据
MODELS_DIR = ROOT_DIR / "models"    # 模型目录：存放训练好的模型权重和配置
LOGS_DIR = ROOT_DIR / "logs"        # 日志目录：存放 TensorBoard 训练日志
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"  # 检查点目录：存放训练过程中的模型检查点

# ========== 训练参数 ==========
BATCH_SIZE = 10     # 每批训练的样本数
LR = 1e-5           # 学习率（Adam 优化器）
EPOCHS = 3          # 训练轮数

SAVE_STEPS = 400    # 每隔多少步保存一次模型并记录 loss
