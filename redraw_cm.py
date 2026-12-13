# -*- coding: utf-8 -*-
"""
从 outputs/final_train_state.json 的 confusion_matrix 重绘主实验混淆矩阵。
用途：修复早期绘图未设置中文字体导致的中文方框问题；数据不变，仅重绘。
覆盖 outputs/curves/confusion_matrix.png，并同步到 ppt_build/assets/。
"""
import json
import shutil
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parent
for _fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc"):
    try:
        fm.fontManager.addfont(_fp)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from core import config as C  # noqa: E402

state = json.loads((C.OUTPUT_DIR / "final_train_state.json").read_text(encoding="utf-8"))
cm = np.array(state["confusion_matrix"], dtype=float)
labels = C.CLASS_NAMES
cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=160)
im = ax.imshow(cm_norm, cmap="RdPu", vmin=0, vmax=1)
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=10)
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlabel("预测类别", fontsize=11)
ax.set_ylabel("真实类别", fontsize=11)
ax.set_title("测试集混淆矩阵（行归一化）", fontsize=13, fontweight="bold")
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{int(cm[i, j])}\n{cm_norm[i, j] * 100:.0f}%",
                ha="center", va="center", fontsize=9,
                color="white" if cm_norm[i, j] > 0.5 else "#333333")
cb = fig.colorbar(im, fraction=0.046, pad=0.04)
cb.ax.tick_params(labelsize=9)
fig.tight_layout()

out = C.CURVE_DIR / "confusion_matrix.png"
fig.savefig(out, bbox_inches="tight")
plt.close(fig)
print("saved", out, out.stat().st_size, "bytes")

dst = ROOT / "ppt_build" / "assets" / "confusion_matrix.png"
shutil.copyfile(out, dst)
print("copied to", dst)
