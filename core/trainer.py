# -*- coding: utf-8 -*-
"""
训练管理模块
============
对应“训练管理”页面的全部后端能力：

- 后台线程执行训练，前端通过 /api/train/state 轮询进度、日志与曲线数据
- 支持 4 种模型、优化器（Adam/AdamW/SGD）、学习率调度器（Step/Cosine/Plateau）
- 支持 Checkpoint 定时存盘、断点续训、删除 Checkpoint
- 训练结束自动在测试集评估，生成混淆矩阵与分类报告
- 自动把最佳权重保存到 models/_last_trained.pth 与 models/flower_model.pth
"""

import copy
import json
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as _fm
from sklearn.metrics import confusion_matrix, classification_report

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


def _now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class TrainManager:
    """单例训练管理器（Flask 进程内一个后台训练线程）。"""

    def __init__(self):
        self._lock = threading.RLock()
        self._thread = None
        self._stop_event = threading.Event()
        self._state = self._idle_state()
        self._history = self._empty_history()
        self._ckpt_meta = self._load_ckpt_meta()
        # 最近一次训练的模型对象与配置，供“模型管理 → 保存当前模型”使用
        self.last_model = None
        self.last_cfg = None
        self.last_best_acc = None
        self.last_test_acc = None

    # ------------------------------------------------------------------ state
    @staticmethod
    def _empty_history():
        return {"train_loss": [], "train_acc": [], "val_loss": [],
                "val_acc": [], "lr": []}

    def _idle_state(self):
        return {
            "status": "idle",          # idle / running / stopped / done / error
            "progress": 0.0,
            "epoch": 0,
            "total_epochs": 0,
            "phase": "空闲",
            "message": "尚未开始训练",
            "logs": [],
            "started_at": None,
            "finished_at": None,
            "best_acc": 0.0,
            "test_acc": None,
            "test_loss": None,
            "model_name": None,
            "used_pretrained": False,
            "params_m": None,
            "confusion_matrix": None,
            "class_report": None,
        }

    def _log(self, msg):
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            self._state["logs"].append(line)
            if len(self._state["logs"]) > 400:
                self._state["logs"] = self._state["logs"][-400:]
        print(line, flush=True)

    def get_state(self):
        with self._lock:
            snap = copy.deepcopy(self._state)
            snap["history"] = copy.deepcopy(self._history)
            snap["checkpoint"] = copy.deepcopy(self._ckpt_meta)
            return snap

    # ------------------------------------------------------------- checkpoint
    def _load_ckpt_meta(self):
        if C.LATEST_CKPT_META.exists():
            try:
                return json.loads(C.LATEST_CKPT_META.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def _save_ckpt_meta(self, meta):
        self._ckpt_meta = meta
        C.LATEST_CKPT_META.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def delete_checkpoint(self):
        with self._lock:
            for p in (C.LATEST_CKPT, C.LATEST_CKPT_META):
                if p.exists():
                    p.unlink()
            self._ckpt_meta = None
            return True

    def get_checkpoint_meta(self):
        with self._lock:
            return copy.deepcopy(self._ckpt_meta)

    # ------------------------------------------------------------------ start
    def is_running(self):
        with self._lock:
            return self._state["status"] == "running"

    def start(self, cfg: dict, resume: bool = False):
        """启动训练。cfg 为前端表单参数；resume=True 时从 latest_checkpoint 续训。"""
        with self._lock:
            if self._state["status"] == "running":
                return False, "已有训练正在进行，请先停止或等待完成。"

            # 续训：以 checkpoint 中保存的配置为准
            if resume:
                if not C.LATEST_CKPT.exists():
                    return False, "没有可续训的 Checkpoint。"
                try:
                    request_epochs = cfg.get("epochs")
                    ckpt = torch.load(C.LATEST_CKPT, map_location="cpu", weights_only=False)
                    cfg = dict(ckpt.get("config", {}))
                    cfg["_resume_ckpt"] = str(C.LATEST_CKPT)
                    # 总轮数：优先使用前端表单值（可延长训练），否则用 checkpoint 记录值
                    if request_epochs:
                        cfg["epochs"] = int(request_epochs)
                    elif cfg.get("epochs") is None:
                        cfg["epochs"] = ckpt.get("total_epochs", 20)
                except Exception as e:
                    return False, f"读取 Checkpoint 失败：{e}"

            # 校验数据划分
            samples = dm.get_split_samples()
            if not samples or not samples.get("train"):
                return False, "请先在“数据管理”页加载数据集并执行数据划分。"

            # 规范化配置
            cfg = self._normalize_cfg(cfg)

            self._stop_event.clear()
            self._state = self._idle_state()
            self._state["status"] = "running"
            self._state["phase"] = "准备中"
            self._state["total_epochs"] = cfg["epochs"]
            self._state["model_name"] = cfg["model"]
            self._state["started_at"] = _now()
            self._history = self._empty_history()

            self._thread = threading.Thread(
                target=self._run_safe, args=(cfg,), daemon=True, name="flower-train")
            self._thread.start()
            return True, "训练已启动"

    def stop(self):
        if self.is_running():
            self._stop_event.set()
            self._log("收到停止请求，将在当前 epoch 结束后停止……")
            return True
        return False

    @staticmethod
    def _normalize_cfg(cfg):
        merged = dict(C.DEFAULT_TRAIN_CONFIG)
        merged.update({k: v for k, v in (cfg or {}).items() if v is not None})
        merged["epochs"] = max(1, int(merged.get("epochs", 20)))
        merged["lr"] = float(merged.get("lr", 1e-3))
        merged["batch_size"] = int(merged.get("batch_size", 16))
        merged["weight_decay"] = float(merged.get("weight_decay", 0.0))
        merged["ckpt_interval"] = int(merged.get("ckpt_interval", 5))
        merged["model"] = str(merged.get("model", "custom_cnn")).lower()
        merged["optimizer"] = str(merged.get("optimizer", "Adam"))
        merged["scheduler"] = str(merged.get("scheduler", "step"))
        merged["pretrained"] = bool(merged.get("pretrained", True))
        return merged

    # ------------------------------------------------------------------- run
    def _run_safe(self, cfg):
        try:
            self._run(cfg)
        except Exception as e:
            with self._lock:
                self._state["status"] = "error"
                self._state["phase"] = "训练异常"
                self._state["message"] = f"{type(e).__name__}: {e}"
                self._state["finished_at"] = _now()
            self._log("训练异常：\n" + traceback.format_exc())

    def _run(self, cfg):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._log(f"运行设备：{device}" +
                  (f"（{torch.cuda.get_device_name(0)}）" if device.type == "cuda" else ""))

        # 1) 数据 -------------------------------------------------------------
        self._state["phase"] = "加载数据"
        loaders = dm.build_dataloaders(cfg["batch_size"])
        self._log(f"数据加载完成：训练 {loaders['train_size']} / "
                  f"验证 {loaders['val_size']} / 测试 {loaders['test_size']} 张")

        # 2) 模型 -------------------------------------------------------------
        self._state["phase"] = "构建模型"
        model, used_pretrained = build_model(
            cfg["model"], num_classes=C.NUM_CLASSES, pretrained=cfg["pretrained"])
        model.to(device)
        total_p, trainable_p = count_parameters(model)
        self.last_model = model
        self.last_cfg = cfg
        with self._lock:
            self._state["used_pretrained"] = used_pretrained
            self._state["params_m"] = round(total_p / 1e6, 2)
        self._log(f"模型 {cfg['model']}：总参数 {total_p/1e6:.2f}M，"
                  f"可训练 {trainable_p/1e6:.2f}M，预训练权重={'已加载' if used_pretrained else '未使用/随机初始化'}")

        # 3) 损失 / 优化器 / 调度器 ------------------------------------------
        criterion = nn.CrossEntropyLoss()
        if cfg["optimizer"] == "SGD":
            optimizer = SGD(model.parameters(), lr=cfg["lr"], momentum=0.9,
                            weight_decay=cfg["weight_decay"])
        elif cfg["optimizer"] == "AdamW":
            optimizer = AdamW(model.parameters(), lr=cfg["lr"],
                              weight_decay=cfg["weight_decay"])
        else:
            optimizer = Adam(model.parameters(), lr=cfg["lr"],
                             weight_decay=cfg["weight_decay"])

        if cfg["scheduler"] == "cosine":
            scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
        elif cfg["scheduler"] == "plateau":
            scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
        elif cfg["scheduler"] == "none":
            scheduler = None
        else:  # step
            scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

        # 4) 断点续训 ---------------------------------------------------------
        start_epoch = 1
        best_acc = 0.0
        resume_path = cfg.get("_resume_ckpt")
        if resume_path and Path(resume_path).exists():
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                try:
                    optimizer.load_state_dict(ckpt["optimizer_state"])
                except Exception:
                    pass
            if scheduler is not None and ckpt.get("scheduler_state"):
                try:
                    scheduler.load_state_dict(ckpt["scheduler_state"])
                except Exception:
                    pass
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            best_acc = float(ckpt.get("best_acc", 0.0))
            self._log(f"已从 Checkpoint 续训：从第 {start_epoch} 轮开始，"
                      f"历史最佳验证准确率 {best_acc:.2f}%")

        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        # 5) 训练循环 ---------------------------------------------------------
        n_epochs = cfg["epochs"]
        n_batches = len(loaders["train"])
        best_ckpt_path = C.CKPT_DIR / f"best_{cfg['model']}.pth"
        t0 = time.time()

        for epoch in range(start_epoch, n_epochs + 1):
            if self._stop_event.is_set():
                self._log("训练已被手动停止。")
                break

            with self._lock:
                self._state["epoch"] = epoch
                self._state["phase"] = f"训练中 Epoch {epoch}/{n_epochs}"

            train_loss, train_acc = self._train_one_epoch(
                model, loaders["train"], criterion, optimizer, device,
                scaler, use_amp, epoch, n_epochs, n_batches)

            if self._stop_event.is_set():
                self._log("训练已被手动停止。")
                break

            val_loss, val_acc = self._evaluate(
                model, loaders["val"], criterion, device, use_amp)

            cur_lr = optimizer.param_groups[0]["lr"]
            self._history["train_loss"].append(round(train_loss, 4))
            self._history["train_acc"].append(round(train_acc, 2))
            self._history["val_loss"].append(round(val_loss, 4))
            self._history["val_acc"].append(round(val_acc, 2))
            self._history["lr"].append(cur_lr)
            self._save_history()

            self._log(
                f"Epoch {epoch}/{n_epochs} 汇总 | train_loss={train_loss:.4f} "
                f"train_acc={train_acc:.2f}% | val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.2f}% | lr={cur_lr:.2e}")

            # 调度器步进
            if scheduler is not None:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_acc)
                else:
                    scheduler.step()

            # 最佳模型
            if val_acc > best_acc:
                best_acc = val_acc
                self._save_checkpoint(
                    best_ckpt_path, model, optimizer, scheduler, epoch,
                    best_acc, cfg, extra={"best": True})
                self._log(f"★ 验证准确率提升至 {best_acc:.2f}%，已保存最佳权重。")

            # 定时 checkpoint（断点续训）
            interval = cfg["ckpt_interval"]
            if interval and interval > 0 and epoch % interval == 0:
                self._save_checkpoint(
                    C.LATEST_CKPT, model, optimizer, scheduler, epoch,
                    best_acc, cfg, extra={"best": False})
                self._save_ckpt_meta({
                    "epoch": epoch,
                    "total_epochs": n_epochs,
                    "best_acc": round(best_acc, 2),
                    "model_name": cfg["model"],
                    "saved_at": _now(),
                    "status": "running",
                    "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                })
                self._log(f"已保存 Checkpoint（第 {epoch} 轮）。")

            # 进度
            with self._lock:
                self._state["progress"] = round(epoch / n_epochs * 100, 1)
                self._state["best_acc"] = round(best_acc, 2)

        # 6) 收尾：测试评估 + 产物 --------------------------------------------
        stopped = self._stop_event.is_set()
        if not stopped:
            self._state["phase"] = "测试集评估"
            self._log("训练结束，正在加载最佳模型在测试集上评估……")
            if best_ckpt_path.exists():
                ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                model.load_state_dict(ckpt["model_state"])
            test_loss, test_acc, y_true, y_pred = self._evaluate(
                model, loaders["test"], criterion, device, use_amp, return_preds=True)
            self._log(f"测试集结果：loss={test_loss:.4f} | Top-1 准确率={test_acc:.2f}%")
            self.last_best_acc = round(best_acc, 2)
            self.last_test_acc = round(test_acc, 2)

            cm = confusion_matrix(y_true, y_pred, labels=list(range(C.NUM_CLASSES)))
            report = classification_report(
                y_true, y_pred, labels=list(range(C.NUM_CLASSES)),
                target_names=C.CLASS_NAMES, output_dict=True, zero_division=0)
            self._plot_confusion_matrix(cm)
            with self._lock:
                self._state["test_acc"] = round(test_acc, 2)
                self._state["test_loss"] = round(test_loss, 4)
                self._state["confusion_matrix"] = cm.tolist()
                self._state["class_report"] = self._compact_report(report)

            # 保存最终模型到 models/（供推理页直接使用）
            self._export_model_files(model, cfg, best_acc, test_acc)

            with self._lock:
                self._state["status"] = "done"
                self._state["phase"] = "训练完成"
                self._state["progress"] = 100.0
                self._state["message"] = f"训练完成，测试集准确率 {test_acc:.2f}%"
                self._state["finished_at"] = _now()
            self._log(f"全部完成，总用时 {(time.time()-t0)/60:.1f} 分钟。")
        else:
            # 停止时也尽量保存一个 checkpoint，便于续训
            if cfg["ckpt_interval"] and cfg["ckpt_interval"] > 0:
                self._save_checkpoint(
                    C.LATEST_CKPT, model, optimizer, scheduler,
                    self._state["epoch"], best_acc, cfg, extra={"best": False})
                self._save_ckpt_meta({
                    "epoch": self._state["epoch"],
                    "total_epochs": n_epochs,
                    "best_acc": round(best_acc, 2),
                    "model_name": cfg["model"],
                    "saved_at": _now(),
                    "status": "stopped",
                    "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
                })
            with self._lock:
                self._state["status"] = "stopped"
                self._state["phase"] = "已停止"
                self._state["message"] = "训练已被手动停止，可通过“断点续训”继续。"
                self._state["finished_at"] = _now()

    # ------------------------------------------------------------- epoch ops
    def _train_one_epoch(self, model, loader, criterion, optimizer, device,
                         scaler, use_amp, epoch, n_epochs, n_batches):
        model.train()
        loss_sum, correct, total = 0.0, 0, 0
        for bi, (images, targets) in enumerate(loader, start=1):
            if self._stop_event.is_set():
                break
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            loss_sum += loss.item() * images.size(0)
            correct += (logits.argmax(1) == targets).sum().item()
            total += images.size(0)

            # 批次级进度（同一 epoch 内平滑推进）
            frac = (epoch - 1 + bi / n_batches) / n_epochs * 100
            with self._lock:
                self._state["progress"] = round(min(frac, 99.0), 1)
            if bi % 20 == 0 or bi == n_batches:
                self._log(f"  Epoch {epoch}/{n_epochs} batch {bi}/{n_batches} "
                          f"loss={loss.item():.4f}")
        return loss_sum / max(total, 1), 100.0 * correct / max(total, 1)

    @torch.no_grad()
    def _evaluate(self, model, loader, criterion, device, use_amp, return_preds=False):
        model.eval()
        loss_sum, correct, total = 0.0, 0, 0
        all_pred, all_true = [], []
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            preds = logits.argmax(1)
            loss_sum += loss.item() * images.size(0)
            correct += (preds == targets).sum().item()
            total += images.size(0)
            if return_preds:
                all_pred.extend(preds.cpu().tolist())
                all_true.extend(targets.cpu().tolist())
        acc = 100.0 * correct / max(total, 1)
        if return_preds:
            return loss_sum / max(total, 1), acc, all_true, all_pred
        return loss_sum / max(total, 1), acc

    # ------------------------------------------------------------- artifacts
    def _save_checkpoint(self, path, model, optimizer, scheduler, epoch,
                         best_acc, cfg, extra=None):
        payload = {
            "format": "flower-web-v1",
            "model_name": cfg["model"],
            "class_names": C.CLASS_NAMES,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "total_epochs": cfg["epochs"],
            "best_acc": best_acc,
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "saved_at": _now(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    def _save_history(self):
        try:
            C.LAST_HISTORY_FILE.write_text(
                json.dumps(self._history, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _export_model_files(self, model, cfg, best_acc, test_acc):
        """训练完成后写入 models/_last_trained.pth 与 flower_model.pth。"""
        payload = {
            "format": "flower-web-v1",
            "model_name": cfg["model"],
            "class_names": C.CLASS_NAMES,
            "model_state": model.state_dict(),
            "best_acc": round(best_acc, 2),
            "test_acc": round(test_acc, 2),
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
            "saved_at": _now(),
        }
        torch.save(payload, C.MODELS_DIR / "_last_trained.pth")
        torch.save(payload, C.MODELS_DIR / "flower_model.pth")
        # 同名 .meta.json 侧车文件，模型列表页无需加载权重即可展示指标
        for name in ("_last_trained.pth", "flower_model.pth"):
            sidecar = C.MODELS_DIR / (name + ".meta.json")
            sidecar.write_text(
                json.dumps({k: v for k, v in payload.items() if k != "model_state"},
                           ensure_ascii=False, indent=2, default=str),
                encoding="utf-8")

    @staticmethod
    def _compact_report(report):
        out = {}
        for cls in C.CLASS_NAMES:
            if cls in report:
                out[cls] = {
                    "precision": round(report[cls]["precision"], 4),
                    "recall": round(report[cls]["recall"], 4),
                    "f1": round(report[cls]["f1-score"], 4),
                    "support": int(report[cls]["support"]),
                }
        out["macro_avg"] = {
            "precision": round(report["macro avg"]["precision"], 4),
            "recall": round(report["macro avg"]["recall"], 4),
            "f1": round(report["macro avg"]["f1-score"], 4),
        }
        out["weighted_avg"] = {
            "precision": round(report["weighted avg"]["precision"], 4),
            "recall": round(report["weighted avg"]["recall"], 4),
            "f1": round(report["weighted avg"]["f1-score"], 4),
        }
        return out

    def _plot_confusion_matrix(self, cm):
        try:
            fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=130)
            cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(cm_norm, cmap="RdPu", vmin=0, vmax=1)
            ax.set_xticks(range(C.NUM_CLASSES))
            ax.set_yticks(range(C.NUM_CLASSES))
            ax.set_xticklabels(C.CLASS_NAMES, rotation=35, ha="right", fontsize=9)
            ax.set_yticklabels(C.CLASS_NAMES, fontsize=9)
            ax.set_xlabel("预测类别")
            ax.set_ylabel("真实类别")
            ax.set_title("测试集混淆矩阵（行归一化）")
            for i in range(C.NUM_CLASSES):
                for j in range(C.NUM_CLASSES):
                    ax.text(j, i, f"{cm[i, j]}\n{cm_norm[i, j]*100:.0f}%",
                            ha="center", va="center", fontsize=8,
                            color="white" if cm_norm[i, j] > 0.5 else "#333")
            fig.colorbar(im, fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(C.CURVE_DIR / "confusion_matrix.png", bbox_inches="tight")
            plt.close(fig)
        except Exception:
            traceback.print_exc()


# 全局单例
train_manager = TrainManager()
