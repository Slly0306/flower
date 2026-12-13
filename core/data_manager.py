# -*- coding: utf-8 -*-
"""
数据管理模块
============
对应“数据管理”页面的全部后端能力：

1. scan_dataset(root)      扫描数据集根目录，统计 5 类图片数量、生成样本预览
2. make_split(...)         按 70/15/15（可调）分层划分 train/val/test
3. 数据增强 transform      水平翻转 / 随机裁剪 / 颜色抖动 / 随机擦除 / 旋转角度
4. build_dataloaders(...)   依据当前划分与增强配置构建 DataLoader
5. 状态持久化               数据集路径、划分结果、增强配置写入 outputs/app_state.json
"""

import json
import random
import threading
from datetime import datetime
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from core import config as C

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_lock = threading.RLock()

# 内存中的全局数据状态（启动时从 app_state.json 恢复）
_state = {
    "dataset_root": str(C.DEFAULT_DATASET_DIR),
    "dataset": None,          # scan_dataset 的结果
    "split": None,            # make_split 的结果（含样本清单与计数）
    "augment": dict(C.DEFAULT_AUGMENT),
    "batch_size": C.DEFAULT_BATCH_SIZE,
}


# ---------------------------------------------------------------------------
# 状态持久化
# ---------------------------------------------------------------------------
def _persist():
    """把可序列化的状态写入 app_state.json（样本清单不写，避免文件过大）。"""
    try:
        payload = {
            "dataset_root": _state["dataset_root"],
            "augment": _state["augment"],
            "batch_size": _state["batch_size"],
            "split_counts": (_state["split"] or {}).get("counts"),
            "split_ratios": (_state["split"] or {}).get("ratios"),
            "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        C.STATE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def load_persisted_state():
    """服务启动时调用：恢复路径 / 增强 / batch size；若数据集仍存在则重新扫描。"""
    with _lock:
        if C.STATE_FILE.exists():
            try:
                saved = json.loads(C.STATE_FILE.read_text(encoding="utf-8"))
                if saved.get("dataset_root"):
                    _state["dataset_root"] = saved["dataset_root"]
                if saved.get("augment"):
                    aug = dict(C.DEFAULT_AUGMENT)
                    aug.update(saved["augment"])
                    _state["augment"] = aug
                if saved.get("batch_size"):
                    _state["batch_size"] = int(saved["batch_size"])
            except Exception:
                pass
        # 自动恢复数据集扫描结果（不恢复划分清单，划分需重新执行，保证与当前代码一致）
        root = Path(_state["dataset_root"])
        if root.exists():
            _state["dataset"] = scan_dataset(str(root))
            if _state["dataset"]["found"]:
                _state["dataset_root"] = str(root)


def get_state():
    with _lock:
        return {
            "dataset_root": _state["dataset_root"],
            "dataset": _state["dataset"],
            "split": _public_split(_state["split"]),
            "augment": dict(_state["augment"]),
            "batch_size": _state["batch_size"],
        }


def _public_split(split):
    """对外暴露的划分信息（不含完整路径清单，避免响应过大）。"""
    if not split:
        return None
    return {
        "ratios": split["ratios"],
        "counts": split["counts"],
        "total": split["total"],
        "seed": split["seed"],
        "created_at": split["created_at"],
    }


# ---------------------------------------------------------------------------
# 数据集扫描
# ---------------------------------------------------------------------------
def _list_images(folder: Path):
    return sorted([p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in IMG_EXTS])


def scan_dataset(root: str):
    """
    扫描数据集根目录。

    支持两种常见结构：
      A. root/daisy/*.jpg ...（Kaggle 原始结构，推荐）
      B. root/train/<class>、root/test/<class>（已划分结构，自动合并统计）
    返回结构化摘要，供前端渲染统计卡片与样本预览。
    """
    root = Path(root)
    result = {
        "root": str(root),
        "found": False,
        "total": 0,
        "classes": [],
        "message": "",
    }
    if not root.exists() or not root.is_dir():
        result["message"] = "数据集路径不存在，请检查后重新加载。"
        return result

    # 收集 类别名 -> [图片路径]
    class_files = {}

    # 结构 B：train/val/test 下的类别文件夹
    for split_name in ("train", "val", "test"):
        split_dir = root / split_name
        if split_dir.is_dir():
            for sub in sorted(split_dir.iterdir()):
                if sub.is_dir():
                    key = sub.name.lower()
                    class_files.setdefault(key, []).extend(_list_images(sub))

    # 结构 A：根目录直接是类别文件夹
    if not class_files:
        for sub in sorted(root.iterdir()):
            if sub.is_dir():
                imgs = _list_images(sub)
                if imgs:
                    class_files[sub.name.lower()] = imgs

    if not class_files:
        result["message"] = "未在该目录下找到类别子文件夹或图片，请确认路径包含 daisy/rose 等类别目录。"
        return result

    # 按标准 5 类顺序输出，未知类别追加在后面
    ordered = [c for c in C.CLASS_NAMES if c in class_files]
    ordered += [c for c in class_files if c not in C.CLASS_NAMES]

    classes = []
    total = 0
    for name in ordered:
        files = class_files[name]
        total += len(files)
        # 均匀挑选 3 张样本用于预览（避免总是前几张）
        samples = _pick_samples(files, 3)
        classes.append({
            "name": name,
            "cn": C.CLASS_NAMES_CN.get(name, name),
            "color": C.CLASS_COLORS.get(name, "#868E96"),
            "count": len(files),
            "samples": [str(p) for p in samples],
        })

    result.update(found=True, total=total, classes=classes,
                  message=f"成功加载 {total} 张图片，共 {len(classes)} 个类别。")
    return result


def _pick_samples(files, n=3):
    if not files:
        return []
    if len(files) <= n:
        return files[:]
    idxs = [round(i * (len(files) - 1) / (n - 1)) for i in range(n)]
    picked, seen = [], set()
    for i in idxs:
        if i not in seen:
            picked.append(files[i])
            seen.add(i)
    return picked


def load_dataset(root: str):
    """加载数据集并写入全局状态。"""
    with _lock:
        scan = scan_dataset(root)
        _state["dataset_root"] = str(Path(root))
        _state["dataset"] = scan
        _state["split"] = None  # 更换数据集后需重新划分
        _persist()
        return scan


# ---------------------------------------------------------------------------
# 数据划分（分层抽样，固定种子，可复现）
# ---------------------------------------------------------------------------
def make_split(train_ratio: float, val_ratio: float, test_ratio: float,
               batch_size: int = None, seed: int = C.RANDOM_SEED):
    """
    按比例对每个类别做分层划分，保证 train/val/test 类别分布一致。
    返回划分摘要；完整样本清单保存在内存 _state["split"]。
    """
    with _lock:
        dataset = _state["dataset"]
        if not dataset or not dataset.get("found"):
            raise ValueError("请先在“数据管理”页加载数据集。")

        # 比例归一化（防止滑块之和不为 1）
        total_ratio = train_ratio + val_ratio + test_ratio
        if total_ratio <= 0:
            raise ValueError("划分比例之和必须大于 0。")
        r_train = train_ratio / total_ratio
        r_val = val_ratio / total_ratio
        r_test = test_ratio / total_ratio

        # 重新扫描以拿到完整路径（scan 结果里只保留了样本预览）
        root = Path(_state["dataset_root"])
        class_files = {}
        for split_name in ("train", "val", "test"):
            split_dir = root / split_name
            if split_dir.is_dir():
                for sub in sorted(split_dir.iterdir()):
                    if sub.is_dir():
                        class_files.setdefault(sub.name.lower(), []).extend(_list_images(sub))
        if not class_files:
            for sub in sorted(root.iterdir()):
                if sub.is_dir():
                    imgs = _list_images(sub)
                    if imgs:
                        class_files[sub.name.lower()] = imgs

        rng = random.Random(seed)
        split_samples = {"train": [], "val": [], "test": []}
        counts = {"train": 0, "val": 0, "test": 0}
        per_class = {}

        for cls_name in C.CLASS_NAMES:
            files = class_files.get(cls_name, [])
            if not files:
                continue
            files = files[:]
            rng.shuffle(files)
            n = len(files)
            n_train = int(round(n * r_train))
            n_val = int(round(n * r_val))
            # 剩余全部给 test，避免取整误差导致丢图
            n_test = n - n_train - n_val
            if n_test < 0:
                n_val += n_test
                n_test = 0
            train_files = files[:n_train]
            val_files = files[n_train:n_train + n_val]
            test_files = files[n_train + n_val:]

            label = C.CLASS_NAMES.index(cls_name)
            for p in train_files:
                split_samples["train"].append((str(p), label))
            for p in val_files:
                split_samples["val"].append((str(p), label))
            for p in test_files:
                split_samples["test"].append((str(p), label))
            counts["train"] += len(train_files)
            counts["val"] += len(val_files)
            counts["test"] += len(test_files)
            per_class[cls_name] = {
                "train": len(train_files), "val": len(val_files), "test": len(test_files)
            }

        # 若数据集含 5 类之外的类别，也纳入（标签追加），保证不丢图
        extra = [c for c in class_files if c not in C.CLASS_NAMES]
        for cls_name in extra:
            files = class_files[cls_name][:]
            rng.shuffle(files)
            n = len(files)
            n_train = int(round(n * r_train))
            n_val = int(round(n * r_val))
            label = len(C.CLASS_NAMES) + extra.index(cls_name)
            for p in files[:n_train]:
                split_samples["train"].append((str(p), label))
            for p in files[n_train:n_train + n_val]:
                split_samples["val"].append((str(p), label))
            for p in files[n_train + n_val:]:
                split_samples["test"].append((str(p), label))
            counts["train"] += n_train
            counts["val"] += n_val
            counts["test"] += n - n_train - n_val

        if batch_size:
            _state["batch_size"] = int(batch_size)

        split = {
            "ratios": {"train": round(r_train, 4), "val": round(r_val, 4), "test": round(r_test, 4)},
            "counts": counts,
            "total": sum(counts.values()),
            "per_class": per_class,
            "seed": seed,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "samples": split_samples,
        }
        _state["split"] = split
        _persist()
        return _public_split(split)


def get_split_samples():
    with _lock:
        if not _state["split"]:
            return None
        return _state["split"]["samples"]


# ---------------------------------------------------------------------------
# 数据增强与 DataLoader
# ---------------------------------------------------------------------------
def update_augment(aug: dict):
    with _lock:
        merged = dict(C.DEFAULT_AUGMENT)
        merged.update({k: v for k, v in (aug or {}).items() if k in C.DEFAULT_AUGMENT})
        # 类型校正
        merged["rotation"] = int(float(merged.get("rotation", 15)))
        for k in ("hflip", "random_crop", "color_jitter", "random_erasing"):
            merged[k] = bool(merged.get(k, False))
        _state["augment"] = merged
        _persist()
        return dict(merged)


def get_augment():
    with _lock:
        return dict(_state["augment"])


def set_batch_size(bs: int):
    with _lock:
        _state["batch_size"] = int(bs)
        _persist()


def build_train_transform(aug: dict = None):
    """训练集增强流水线（仅作用于训练集）。"""
    aug = aug or get_augment()
    ops = []
    if aug.get("random_crop", True):
        ops.append(transforms.RandomResizedCrop(C.IMG_SIZE, scale=(0.8, 1.0), antialias=True))
    else:
        ops.append(transforms.Resize((C.IMG_SIZE, C.IMG_SIZE), antialias=True))
    if aug.get("hflip", True):
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    rotation = int(aug.get("rotation", 15) or 0)
    if rotation > 0:
        ops.append(transforms.RandomRotation(degrees=rotation))
    if aug.get("color_jitter", True):
        ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD))
    if aug.get("random_erasing", False):
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)))
    return transforms.Compose(ops)


def build_eval_transform():
    """验证/测试集确定性预处理：缩放 256 → 中心裁剪 224。"""
    return transforms.Compose([
        transforms.Resize(C.RESIZE_SIZE, antialias=True),
        transforms.CenterCrop(C.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(C.IMAGENET_MEAN, C.IMAGENET_STD),
    ])


class FlowerDataset(Dataset):
    """根据 (图片路径, 标签) 清单构建的数据集。"""

    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_dataloaders(batch_size: int = None):
    """
    依据当前划分构建 train/val/test DataLoader。
    Windows 下 num_workers=0，避免多进程 DataLoader 报错。
    """
    samples = get_split_samples()
    if not samples:
        raise ValueError("尚未执行数据划分，请先在“数据管理”页点击“执行划分”。")

    bs = int(batch_size or _state["batch_size"] or C.DEFAULT_BATCH_SIZE)
    train_tf = build_train_transform()
    eval_tf = build_eval_transform()

    train_ds = FlowerDataset(samples["train"], train_tf)
    val_ds = FlowerDataset(samples["val"], eval_tf)
    test_ds = FlowerDataset(samples["test"], eval_tf)

    loader_kw = dict(num_workers=0, pin_memory=False)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=False, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, **loader_kw)

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
    }
