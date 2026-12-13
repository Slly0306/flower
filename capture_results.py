# -*- coding: utf-8 -*-
"""
训练结束后运行：从 Flask 服务 /api/train/state 拉取完整训练状态
（含 history、混淆矩阵、分类报告、最终指标），落盘为 outputs/final_train_state.json，
供 make_report.py 生成项目报告使用。
"""
import json
import urllib.request
from pathlib import Path

from core import config as C

URL = "http://127.0.0.1:5000/api/train/state"


def main():
    with urllib.request.urlopen(URL, timeout=10) as r:
        state = json.loads(r.read().decode("utf-8"))
    out = C.OUTPUT_DIR / "final_train_state.json"
    out.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out)
    print("status =", state.get("status"),
          "| test_acc =", state.get("test_acc"),
          "| best_acc =", state.get("best_acc"),
          "| model =", state.get("model_name"),
          "| params =", state.get("params_m"))
    if state.get("class_report"):
        print("class_report keys:", list(state["class_report"].keys()))


if __name__ == "__main__":
    main()
