# -*- coding: utf-8 -*-
"""
推理预测模块
============
对应“推理预测”页面：

- 从 models/ 目录加载训练好的 .pth（兼容网页版 checkpoint 字典与纯 state_dict）
- 对上传图片做与验证集一致的预处理（Resize256 → CenterCrop224 → 归一化）
- 输出 Top-5 类别、中文名、置信度与主题色
- 支持在“模型管理”页切换当前推理模型
"""

import threading
from pathlib import Path

import torch
from PIL import Image

from core import config as C
from core.data_manager import build_eval_transform
from core.models import build_model


class Inferencer:
    def __init__(self):
        self._lock = threading.RLock()
        self.model = None
        self.model_name = None
        self.model_file = None
        self.meta = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ------------------------------------------------------------- loading
    def _build_and_load(self, model_name: str, state_dict: dict):
        model, _ = build_model(model_name, num_classes=C.NUM_CLASSES, pretrained=False)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        model.to(self.device)
        model.eval()
        return model, missing, unexpected

    def load_file(self, file_path: str):
        """加载 models/ 下的 .pth 模型文件，返回摘要信息。"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"模型文件不存在：{path.name}")

        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        # 兼容两种保存格式
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            model_name = ckpt.get("model_name", "custom_cnn")
            state_dict = ckpt["model_state"]
            meta = {k: v for k, v in ckpt.items() if k != "model_state"}
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            model_name = ckpt.get("model_name", "custom_cnn")
            state_dict = ckpt["state_dict"]
            meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
        else:
            # 纯 state_dict：无法判断结构，默认用 CustomCNN
            model_name = "custom_cnn"
            state_dict = ckpt
            meta = {}

        with self._lock:
            self.model, missing, unexpected = self._build_and_load(model_name, state_dict)
            self.model_name = model_name
            self.model_file = path.name
            self.meta = meta

        return {
            "file": path.name,
            "model_name": model_name,
            "best_acc": meta.get("best_acc"),
            "test_acc": meta.get("test_acc"),
            "saved_at": meta.get("saved_at"),
            "missing_keys": len(missing),
            "unexpected_keys": len(unexpected),
        }

    def load_default(self):
        """按优先级加载默认模型：当前指定 → _last_trained.pth → flower_model.pth → 最新 checkpoint。"""
        with self._lock:
            if self.model is not None and self.model_file:
                return {"file": self.model_file, "model_name": self.model_name, "active": True}

        candidates = [
            C.MODELS_DIR / "_last_trained.pth",
            C.MODELS_DIR / "flower_model.pth",
        ]
        for p in candidates:
            if p.exists():
                info = self.load_file(str(p))
                info["active"] = True
                return info

        # 退而求其次：加载最佳 checkpoint
        best = sorted(C.CKPT_DIR.glob("best_*.pth"))
        if best:
            info = self.load_file(str(best[-1]))
            info["active"] = True
            return info

        return None

    def active_info(self):
        with self._lock:
            if self.model is None:
                return None
            return {
                "file": self.model_file,
                "model_name": self.model_name,
                "best_acc": self.meta.get("best_acc"),
                "test_acc": self.meta.get("test_acc"),
                "saved_at": self.meta.get("saved_at"),
                "device": str(self.device),
            }

    # ------------------------------------------------------------- predict
    @torch.no_grad()
    def predict(self, image_path: str, topk: int = 5):
        """对单张图片推理，返回 Top-K 结果列表。"""
        with self._lock:
            if self.model is None:
                info = self.load_default()
                if info is None:
                    raise RuntimeError("尚未训练或保存任何模型，请先在“训练管理”页训练模型。")
            model = self.model
            model.eval()

        img = Image.open(image_path).convert("RGB")
        transform = build_eval_transform()
        x = transform(img).unsqueeze(0).to(self.device)

        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu()
        k = min(topk, C.NUM_CLASSES)
        topv, topi = torch.topk(probs, k)

        results = []
        for v, idx in zip(topv.tolist(), topi.tolist()):
            name = C.CLASS_NAMES[idx]
            results.append({
                "class": name,
                "cn": C.CLASS_NAMES_CN.get(name, name),
                "color": C.CLASS_COLORS.get(name, "#868E96"),
                "prob": round(float(v) * 100, 2),
            })
        return {
            "top1": results[0],
            "topk": results,
            "model_file": self.model_file,
            "model_name": self.model_name,
        }


# 全局单例
inferencer = Inferencer()
