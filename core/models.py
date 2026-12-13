# -*- coding: utf-8 -*-
"""
模型定义模块
============
提供模型配置页中的 4 种网络：

1. custom_cnn ：从零搭建的轻量 CNN（4 层卷积 + BN + 池化 + 全连接）
2. mobilenet_v2：ImageNet 预训练 MobileNetV2，替换分类头为 5 分类
3. resnet18    ：ImageNet 预训练 ResNet18，替换 fc 为 5 分类
4. vgg16       ：ImageNet 预训练 VGG16，替换分类头末层为 5 分类

并提供模型工厂 build_model() 与参数量统计 count_parameters()。
"""

import torch
import torch.nn as nn
from torchvision import models

from core import config as C


# ---------------------------------------------------------------------------
# 1) 从零搭建的轻量 CNN（对应老师界面的 Custom CNN）
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    """Conv2d + BatchNorm2d + ReLU 基础块。"""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class CustomCNN(nn.Module):
    """
    轻量花卉分类 CNN。

    输入 3×224×224：
      4 个卷积阶段（通道 64→128→256→384，每阶段 Conv-BN-ReLU + 2×2 最大池化）
      → 全局平均池化 → Dropout → 全连接 384→128→5
    参数量约 1.3M，CPU 也能较快训练，4GB 显存绰绰有余。
    """

    def __init__(self, num_classes: int = C.NUM_CLASSES, dropout: float = 0.4):
        super().__init__()
        self.features = nn.Sequential(
            # 224 -> 112
            ConvBNReLU(3, 64),
            nn.MaxPool2d(2, 2),
            # 112 -> 56
            ConvBNReLU(64, 128),
            nn.MaxPool2d(2, 2),
            # 56 -> 28
            ConvBNReLU(128, 256),
            nn.MaxPool2d(2, 2),
            # 28 -> 14
            ConvBNReLU(256, 384),
            nn.MaxPool2d(2, 2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(384, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# 预训练权重加载（兼容新旧 torchvision API；下载失败时回退随机初始化）
# ---------------------------------------------------------------------------
def _load_pretrained(builder, weights_enum, pretrained: bool):
    """返回 (model, used_pretrained)。网络不可达时优雅回退。"""
    if pretrained:
        try:
            return builder(weights=weights_enum.IMAGENET1K_V1), True
        except Exception:
            try:
                return builder(pretrained=True), True
            except Exception:
                return builder(weights=None), False
    return builder(weights=None), False


def _build_mobilenet_v2(pretrained: bool, num_classes: int):
    model, used = _load_pretrained(models.mobilenet_v2, models.MobileNet_V2_Weights, pretrained)
    in_features = model.classifier[-1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(in_features, num_classes),
    )
    return model, used


def _build_resnet18(pretrained: bool, num_classes: int):
    model, used = _load_pretrained(models.resnet18, models.ResNet18_Weights, pretrained)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model, used


def _build_vgg16(pretrained: bool, num_classes: int):
    model, used = _load_pretrained(models.vgg16, models.VGG16_Weights, pretrained)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model, used


# ---------------------------------------------------------------------------
# 模型工厂
# ---------------------------------------------------------------------------
def build_model(name: str, num_classes: int = C.NUM_CLASSES,
                pretrained: bool = True, dropout: float = 0.4):
    """
    根据 key 构建模型。
    返回 (model, used_pretrained)。
    """
    name = (name or "custom_cnn").lower()

    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout=dropout), False

    if name == "mobilenet_v2":
        return _build_mobilenet_v2(pretrained, num_classes)

    if name == "resnet18":
        return _build_resnet18(pretrained, num_classes)

    if name == "vgg16":
        return _build_vgg16(pretrained, num_classes)

    raise ValueError(f"未知模型类型：{name}，可选 custom_cnn / mobilenet_v2 / resnet18 / vgg16")


def count_parameters(model: nn.Module):
    """返回 (总参数量, 可训练参数量)。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def model_card_info():
    """
    供 /api/models 使用：返回 4 张卡片的真实参数量（构建时不下载预训练权重）。
    """
    cards = []
    for card in C.MODEL_CARDS:
        try:
            model, _ = build_model(card["key"], pretrained=False)
            total, _ = count_parameters(model)
            params_m = round(total / 1e6, 2)
        except Exception:
            params_m = None
        cards.append({**card, "params_m": params_m})
    return cards
