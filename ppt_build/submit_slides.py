# -*- coding: utf-8 -*-
"""
逐页提交 slide_03..17 到在线稿（使用与交互式 PowerShell 一致的 shell 调用，
规避 Python subprocess 直调 lark-cli.EXE 时 @file 传参差异）。
增量维护 submit_ids.json：{页码: slide_id}，失败即停，重跑自动跳过已成功页。
slide_02 已手动提交（pIU），在此预置。
在 ppt_build 目录运行：python submit_slides.py
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PID = "RcGzsLSGtlHdXHdG8xkcSLlMnHg"
IDF = HERE / "submit_ids.json"

ids = {}
if IDF.exists():
    try:
        ids = json.loads(IDF.read_text(encoding="utf-8"))
    except Exception:
        ids = {}
# slide_02 已通过交互式命令成功提交
ids.setdefault("2", "pIU")

start = 3
for a in sys.argv[1:]:
    if a.startswith("--from="):
        start = int(a.split("=", 1)[1])

for n in range(start, 18):
    key = str(n)
    if ids.get(key):
        print(f"[{n:02d}] skip (recorded {ids[key]})", flush=True)
        continue
    rel = f"./slides/slide_{n:02d}.xml"
    cmd = (f'lark-cli slides +add-slide --no-lint --presentation {PID} '
           f'--slide "@{rel}"')
    proc = subprocess.run(cmd, shell=True, cwd=str(HERE),
                          capture_output=True, text=True, encoding="utf-8",
                          errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    ok, sid = False, None
    try:
        data = json.loads(out[out.index("{"):])
        ok = bool(data.get("ok"))
        sid = (data.get("data") or {}).get("slide_id")
    except Exception:
        pass
    print(f"[{n:02d}] ok={ok} slide_id={sid}", flush=True)
    if not ok or not sid:
        print(out[:1800], flush=True)
        print("STOP at slide", n, "（已成功页已记录，修复后重跑本脚本即可续传）", flush=True)
        break
    ids[key] = sid
    IDF.write_text(json.dumps(ids, ensure_ascii=False, indent=2), encoding="utf-8")

print("recorded:", json.dumps(ids, ensure_ascii=False), flush=True)
print("SUBMIT DONE", flush=True)
