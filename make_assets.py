# -*- coding: utf-8 -*-
"""
生成不依赖训练结果的静态展示素材：
  outputs/figures/dataset_dist.png   五类样本数量分布（主题色柱状图）
  outputs/figures/sample_montage.png  每类 3 张样本拼图（5×3）
供报告与 PPT 使用。
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image

from core import config as C

for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"]:
    if Path(fp).exists():
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

FIG = C.OUTPUT_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# 1) 类别分布柱状图
names = C.CLASS_NAMES
cn = [C.CLASS_NAMES_CN[n] for n in names]
counts = [C.DATASET_COUNTS[n] for n in names]
colors = [C.CLASS_COLORS[n] for n in names]

fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=150)
bars = ax.bar(cn, counts, color=colors, width=0.62, edgecolor="white", linewidth=1.2)
for b, v in zip(bars, counts):
    ax.text(b.get_x() + b.get_width()/2, v + 12, str(v), ha="center",
            fontsize=11, fontweight="bold", color="#1D3529")
ax.set_ylabel("图片数量（张）", fontsize=11)
ax.set_ylim(0, max(counts) * 1.16)
ax.set_title("Kaggle Flowers Recognition 五类样本数量分布（共 4317 张）", fontsize=12.5, color="#16291F")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.28)
ax.tick_params(labelsize=11)
fig.tight_layout()
fig.savefig(FIG / "dataset_dist.png", bbox_inches="tight")
plt.close(fig)
print("saved dataset_dist.png")

# 2) 5×3 样本拼图
fig, axes = plt.subplots(5, 3, figsize=(9.2, 11.6), dpi=140)
for r, name in enumerate(names):
    folder = C.DEFAULT_DATASET_DIR / name
    imgs = sorted([p for p in folder.iterdir() if p.suffix.lower() in
                   {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])
    # 均匀挑 3 张
    idxs = [round(i * (len(imgs) - 1) / 2) for i in range(3)]
    for c, idx in enumerate(idxs):
        ax = axes[r][c]
        try:
            im = Image.open(imgs[idx]).convert("RGB")
            ax.imshow(im)
        except Exception:
            ax.text(0.5, 0.5, "加载失败", ha="center", va="center")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#E2D8C9"); s.set_linewidth(1.0)
    axes[r][0].set_ylabel(f"{cn[r]}\n{name}", fontsize=12, fontweight="bold",
                          color="#16291F", rotation=0, labelpad=46, va="center")
fig.suptitle("五类花卉样本示例（每类 3 张）", fontsize=14, color="#16291F", y=0.995)
fig.tight_layout(rect=[0.06, 0, 1, 0.985])
fig.savefig(FIG / "sample_montage.png", bbox_inches="tight")
plt.close(fig)
print("saved sample_montage.png")
