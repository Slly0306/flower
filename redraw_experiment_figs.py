# -*- coding: utf-8 -*-
"""
实验全部结束后运行：用已修复的中文字体，从 outputs/experiments/<key>/metrics.json
重绘每组的 curves.png 与 confusion_matrix.png，覆盖后台旧进程（字体修复前启动）
产出的中文豆腐块图片。复用 experiments.py 内的绘图函数，保证风格一致。

用法：
    .venv\\Scripts\\python.exe redraw_experiment_figs.py
"""
import json
from pathlib import Path

import numpy as np

import experiments as E  # 仅导入模块级函数/字体配置；__main__ 守卫保证不会跑训练

ROOT = Path(__file__).resolve().parent
EXP_ROOT = ROOT / "outputs" / "experiments"

n = 0
for metrics_path in sorted(EXP_ROOT.glob("*/metrics.json")):
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    out_dir = metrics_path.parent
    key = m.get("key", out_dir.name)
    hist = m.get("history")
    cm = m.get("confusion_matrix")
    if not hist or cm is None:
        print("[skip]", key, "缺 history/confusion_matrix")
        continue
    title = f'{m.get("display_name", key)}（{m.get("epochs", "?")} 轮）'
    E._plot_curves(hist, out_dir / "curves.png", title)
    E._plot_cm(np.array(cm), out_dir / "confusion_matrix.png")
    n += 1
    print("[redrew]", key, "->", out_dir / "curves.png", out_dir / "confusion_matrix.png")

print(f"DONE, {n} groups redrawn")
