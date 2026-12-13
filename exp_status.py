# -*- coding: utf-8 -*-
"""精简查看对比/消融实验进度；--wait 时轮询直到 4 组齐备或约 270s 超时。"""
import json
import sys
import time
from pathlib import Path

P = Path(__file__).resolve().parent / "outputs" / "experiments.json"
KEYS = ["cnn_aug", "cnn_noaug", "mobilenet", "resnet18"]


def load():
    try:
        return json.loads(P.read_text(encoding="utf-8"))
    except Exception:
        return {}


def show(exp):
    print("keys:", list(exp.keys()))
    for k in KEYS:
        m = exp.get(k)
        if not m:
            print(f"  {k:12s} - pending")
            continue
        if "error" in m:
            print(f"  {k:12s} ERROR {m['error']}")
            continue
        cr = m.get("class_report", {}) or {}
        print(f"  {k:12s} test={m.get('test_acc')}  best={m.get('best_val_acc')}  "
              f"macroF1={cr.get('macro_avg_f1')}  params={m.get('params_m')}M  "
              f"min={m.get('train_minutes')}")


if "--wait" in sys.argv:
    deadline = time.time() + 270
    done = False
    while time.time() < deadline:
        exp = load()
        if all(k in exp and "test_acc" in exp[k] for k in KEYS):
            done = True
            break
        time.sleep(15)
    print("ALL 4 DONE" if done else "still running (wait window ended)")

show(load())
