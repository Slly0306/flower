# -*- coding: utf-8 -*-
"""
CV-1 花卉图像分类系统 —— 全局配置
=================================
集中管理路径、类别、图像参数、默认训练超参数与界面配色。
Web 后端（app.py / core/*）共用本文件。
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# 路径配置（全部基于本文件位置，避免工作目录不同导致找不到文件）
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DEFAULT_DATASET_DIR = RAW_DIR / "flowers"          # 默认数据集根目录（含 5 个类别子文件夹）

MODELS_DIR = BASE_DIR / "models"                   # 模型管理页保存的 .pth / .onnx
OUTPUT_DIR = BASE_DIR / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"               # 训练断点 checkpoint
CURVE_DIR = OUTPUT_DIR / "curves"                  # 曲线 / 混淆矩阵图片
UPLOAD_DIR = OUTPUT_DIR / "uploads"                # 推理上传的图片
STATE_FILE = OUTPUT_DIR / "app_state.json"        # 界面状态持久化（数据集路径、划分、增强等）
LAST_HISTORY_FILE = OUTPUT_DIR / "last_history.json"

LATEST_CKPT = CKPT_DIR / "latest_checkpoint.pth"
LATEST_CKPT_META = CKPT_DIR / "latest_checkpoint.json"

for _d in (DATA_DIR, RAW_DIR, DEFAULT_DATASET_DIR, MODELS_DIR, OUTPUT_DIR,
           CKPT_DIR, CURVE_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 数据集：Kaggle Flowers Recognition 标准 5 类
# 类别顺序即模型输出索引顺序（ImageFolder 按文件夹名排序，这里固定为标准顺序）
# ---------------------------------------------------------------------------
CLASS_NAMES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
CLASS_NAMES_CN = {
    "daisy": "雏菊",
    "dandelion": "蒲公英",
    "rose": "玫瑰",
    "sunflower": "向日葵",
    "tulip": "郁金香",
}
# 每类的主题色（用于 Top-5 条形图、样本标签等）
CLASS_COLORS = {
    "daisy": "#F59F00",      # 雏菊 · 暖黄
    "dandelion": "#82C91E",  # 蒲公英 · 草绿
    "rose": "#E64980",       # 玫瑰 · 玫红
    "sunflower": "#F08C00",  # 向日葵 · 橙金
    "tulip": "#7950F2",      # 郁金香 · 堇紫
}
NUM_CLASSES = len(CLASS_NAMES)

# 数据集标准规模（Kaggle Flowers Recognition，用于界面提示与报告）
DATASET_TOTAL = 4317
DATASET_COUNTS = {"daisy": 764, "dandelion": 1052, "rose": 784,
                  "sunflower": 733, "tulip": 984}

# ---------------------------------------------------------------------------
# 图像与训练默认参数（对齐作业要求：224×224、batch_size=16、4GB 显存可运行）
# ---------------------------------------------------------------------------
IMG_SIZE = 224
RESIZE_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RANDOM_SEED = 42

# 数据划分默认比例
DEFAULT_SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_BATCH_SIZE = 16

# 数据增强默认配置（与老师界面一致：前三项默认开启，随机擦除默认关闭，旋转 15°）
DEFAULT_AUGMENT = {
    "hflip": True,        # 水平翻转
    "random_crop": True,  # 随机裁剪
    "color_jitter": True, # 颜色抖动
    "random_erasing": False,  # 随机擦除
    "rotation": 15,       # 旋转角度（度）
}

# 训练超参数默认值（与老师界面一致）
DEFAULT_TRAIN_CONFIG = {
    "model": "custom_cnn",
    "epochs": 20,
    "lr": 0.001,
    "batch_size": 16,
    "optimizer": "Adam",          # Adam / AdamW / SGD
    "weight_decay": 0.0,
    "scheduler": "step",          # step / cosine / plateau / none
    "ckpt_interval": 5,           # 0=不保存, 1/2/5/10=每 N 轮
    "pretrained": True,           # 迁移学习模型是否加载 ImageNet 预训练权重
}

# 模型配置页的 4 张卡片（参数量由后端按真实模型动态统计）
MODEL_CARDS = [
    {
        "key": "custom_cnn",
        "name": "Custom CNN",
        "title": "自定义轻量CNN",
        "desc": "4层卷积+全连接，参数少，训练快，适合4GB显存",
        "tags": ["从零搭建", "轻量快速"],
    },
    {
        "key": "mobilenet_v2",
        "name": "MobileNetV2",
        "title": "轻量移动端网络",
        "desc": "深度可分离卷积，模型小速度快，适合部署",
        "tags": ["迁移学习", "移动端"],
    },
    {
        "key": "resnet18",
        "name": "ResNet18",
        "title": "残差网络",
        "desc": "18层残差网络，迁移学习首选，准确率高",
        "tags": ["迁移学习", "残差连接"],
    },
    {
        "key": "vgg16",
        "name": "VGG16",
        "title": "经典深层网络",
        "desc": "16层VGG网络，结构简单但参数量大",
        "tags": ["经典结构", "深层网络"],
    },
]

# 允许上传的图片格式
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
