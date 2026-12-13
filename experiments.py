# -*- coding: utf-8 -*-
"""
对比实验 / 消融实验脚本（命令行，独立于 Flask 服务）
====================================================
复用 core 包的数据划分、模型工厂与评估口径，保证与 Web 系统完全一致。

实验设计（统一数据划分 seed=42、统一 batch=16、统一 Adam lr=1e-3 + StepLR）：
  1. cnn_aug      ：CustomCNN + 完整数据增强（对比基线 / 消融“开增强”）
  2. cnn_noaug    ：CustomCNN + 关闭全部增强（消融“关增强”）
  3. mobilenet    ：MobileNetV2 迁移学习 + 完整增强（模型对比）
  4. resnet18     ：ResNet18 迁移学习 + 完整增强（模型对比）

用法：
  python experiments.py                 # 跑全部，默认 6 轮
  python experiments.py --epochs 4      # 快速跑全部，4 轮
  python experiments.py --only cnn_aug,resnet18
结果：
  outputs/experiments/<name>/ 下保存 history.json / curves.png / confusion_matrix.png / metrics.json
  outputs/experiments.json      汇总所有实验（增量更新，供报告/PPT 引用）
  outputs/experiments_summary.md 对比表
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import confusion_matrix, classification_report

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm

# 中文字体：避免混淆矩阵等图中的中文标题/坐标轴显示为方框
for _fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc"):
    try:
        _fm.fontManager.addfont(_fp)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from core import config as C
from core import data_manager as dm
from core.models import build_model, count_parameters

EXP_DIR = C.OUTPUT_DIR / "experiments"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SUMMARY_JSON = C.OUTPUT_DIR / "experiments.json"

FULL_AUG = dict(C.DEFAULT_AUGMENT)
NO_AUG = {"hflip": False, "random_crop": False, "color_jitter": False,
          "random_erasing": False, "rotation": 0}

# 实验清单：key -> (展示名, 模型key, 增强配置, 是否预训练)
EXPERIMENTS = {
    "cnn_aug":    ("CustomCNN + 完整增强", "custom_cnn", FULL_AUG, False),
    "cnn_noaug":  ("CustomCNN + 无增强",   "custom_cnn", NO_AUG,   False),
    "mobilenet":  ("MobileNetV2 + 增强",   "mobilenet_v2", FULL_AUG, True),
    "resnet18":  ("ResNet18 + 增强",       "resnet18", FULL_AUG, True),
}


def setup_data():
    """恢复/扫描数据集并执行与 Web 一致的 70/15/15 分层划分（seed=42）。"""
    dm.load_persisted_state()
    state = dm.get_state()
    if not state["dataset"] or not state["dataset"].get("found"):
        # 兜底：直接扫描默认目录
        dm.load_dataset(str(C.DEFAULT_DATASET_DIR))
    dm.make_split(C.DEFAULT_SPLIT["train"], C.DEFAULT_SPLIT["val"],
                 C.DEFAULT_SPLIT["test"], C.DEFAULT_BATCH_SIZE, C.RANDOM_SEED)
    print("[data] 划分完成：", dm.get_state()["split"]["counts"], flush=True)


def run_one(key, display_name, model_key, aug, pretrained, epochs, device):
    out_dir = EXP_DIR / key
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) 数据（按实验切换增强）
    dm.update_augment(aug)
    loaders = dm.build_dataloaders(C.DEFAULT_BATCH_SIZE)

    # 2) 模型
    model, used_pre = build_model(model_key, C.NUM_CLASSES, pretrained=pretrained)
    model.to(device)
    total_p, trainable_p = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state = 0.0, None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        # train
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for images, targets in loaders["train"]:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * images.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += images.size(0)
        tr_loss, tr_acc = loss_sum / total, 100 * correct / total

        # val
        model.eval()
        v_loss_sum, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, targets in loaders["val"]:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                loss = criterion(logits, targets)
                v_loss_sum += loss.item() * images.size(0)
                v_correct += (logits.argmax(1) == targets).sum().item()
                v_total += images.size(0)
        va_loss, va_acc = v_loss_sum / v_total, 100 * v_correct / v_total

        scheduler.step()
        history["train_loss"].append(round(tr_loss, 4))
        history["train_acc"].append(round(tr_acc, 2))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 2))

        if va_acc > best_acc:
            best_acc = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(f"  [{key}] Epoch {epoch}/{epochs} "
              f"train_acc={tr_acc:.2f}% val_acc={va_acc:.2f}% best={best_acc:.2f}%",
              flush=True)

    train_minutes = (time.time() - t0) / 60

    # 3) 用最佳权重在测试集评估
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    y_true, y_pred = [], []
    test_loss_sum, test_correct, test_total = 0.0, 0, 0
    with torch.no_grad():
        for images, targets in loaders["test"]:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            test_loss_sum += loss.item() * images.size(0)
            test_correct += (logits.argmax(1) == targets).sum().item()
            test_total += images.size(0)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
    test_acc = 100 * test_correct / test_total
    test_loss = test_loss_sum / test_total

    cm = confusion_matrix(y_true, y_pred, labels=list(range(C.NUM_CLASSES)))
    report = classification_report(
        y_true, y_pred, labels=list(range(C.NUM_CLASSES)),
        target_names=C.CLASS_NAMES, output_dict=True, zero_division=0)

    # 4) 画图
    _plot_curves(history, out_dir / "curves.png", display_name)
    _plot_cm(cm, out_dir / "confusion_matrix.png")

    metrics = {
        "key": key,
        "display_name": display_name,
        "model": model_key,
        "pretrained_used": bool(used_pre),
        "augment": aug,
        "epochs": epochs,
        "batch_size": C.DEFAULT_BATCH_SIZE,
        "lr": 1e-3,
        "optimizer": "Adam",
        "scheduler": "StepLR(step=10,gamma=0.1)",
        "params_m": round(total_p / 1e6, 2),
        "trainable_params_m": round(trainable_p / 1e6, 2),
        "best_val_acc": round(best_acc, 2),
        "test_acc": round(test_acc, 2),
        "test_loss": round(test_loss, 4),
        "train_minutes": round(train_minutes, 1),
        "history": history,
        "confusion_matrix": cm.tolist(),
        "class_report": {
            cls: {
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1": round(report[cls]["f1-score"], 4),
                "support": int(report[cls]["support"]),
            } for cls in C.CLASS_NAMES
        } | {
            "macro_avg_f1": round(report["macro avg"]["f1-score"], 4),
            "weighted_avg_f1": round(report["weighted avg"]["f1-score"], 4),
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{key}] DONE test_acc={test_acc:.2f}% val_best={best_acc:.2f}% "
          f"time={train_minutes:.1f}min", flush=True)
    return metrics


def _plot_curves(history, path, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], "-o", label="训练损失", color="#E64980")
    axes[0].plot(ep, history["val_loss"], "-s", label="验证损失", color="#0CA678")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].set_title("损失曲线")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(ep, history["train_acc"], "-o", label="训练准确率", color="#E64980")
    axes[1].plot(ep, history["val_acc"], "-s", label="验证准确率", color="#0CA678")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy (%)"); axes[1].set_title("准确率曲线")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _plot_cm(cm, path):
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=130)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    im = ax.imshow(cm_norm, cmap="RdPu", vmin=0, vmax=1)
    ax.set_xticks(range(C.NUM_CLASSES)); ax.set_yticks(range(C.NUM_CLASSES))
    ax.set_xticklabels(C.CLASS_NAMES, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(C.CLASS_NAMES, fontsize=9)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title("测试集混淆矩阵（行归一化）")
    for i in range(C.NUM_CLASSES):
        for j in range(C.NUM_CLASSES):
            ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]*100:.0f}%",
                    ha="center", va="center", fontsize=8,
                    color="white" if cm_norm[i, j] > 0.5 else "#333")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def load_existing():
    if SUMMARY_JSON.exists():
        try:
            return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_summary(results):
    SUMMARY_JSON.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    # Markdown 对比表
    lines = ["# 对比 / 消融实验汇总（统一训练轮数与超参）", "",
             "| 实验 | 模型 | 预训练 | 参数量(M) | 最佳验证Acc(%) | 测试Acc(%) | 宏F1 | 用时(min) |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, m in results.items():
        lines.append(
            f"| {m['display_name']} | {m['model']} | "
            f"{'是' if m['pretrained_used'] else '否'} | {m['params_m']} | "
            f"{m['best_val_acc']:.2f} | {m['test_acc']:.2f} | "
            f"{m['class_report']['macro_avg_f1']:.4f} | {m['train_minutes']:.1f} |")
    (C.OUTPUT_DIR / "experiments_summary.md").write_text(
        "\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--only", type=str, default="",
                        help="逗号分隔的实验 key，如 cnn_aug,resnet18")
    args = parser.parse_args()

    torch.manual_seed(C.RANDOM_SEED)
    np.random.seed(C.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device}, torch={torch.__version__}", flush=True)

    setup_data()

    only = {x.strip() for x in args.only.split(",") if x.strip()}
    results = load_existing()

    for key, (name, model_key, aug, pre) in EXPERIMENTS.items():
        if only and key not in only:
            continue
        print(f"\n===== 实验 {key}: {name} =====", flush=True)
        try:
            metrics = run_one(key, name, model_key, aug, pre, args.epochs, device)
            results[key] = metrics
            save_summary(results)
        except Exception as e:
            print(f"[ERROR] {key} 失败：{e}", flush=True)
            traceback.print_exc()
            results[key] = {"key": key, "error": f"{type(e).__name__}: {e}"}
            save_summary(results)

    print("\n全部实验结束，汇总已写入", SUMMARY_JSON, flush=True)


if __name__ == "__main__":
    main()
