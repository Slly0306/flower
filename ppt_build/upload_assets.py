# -*- coding: utf-8 -*-
"""上传 ppt_build/assets 下所有图片到在线幻灯片，维护 tokens.json（按文件名映射 file_token）。
可重复运行：已上传且 token 存在的文件跳过；加 --force 强制重传。
在 ppt_build 目录下运行：python upload_assets.py [--force]
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

PPT_ID = "RcGzsLSGtlHdXHdG8xkcSLlMnHg"
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
TOKENS = HERE / "tokens.json"

force = "--force" in sys.argv
only = set()
for _a in sys.argv[1:]:
    if _a.startswith("--only="):
        only = {x.strip() for x in _a.split("=", 1)[1].split(",") if x.strip()}
tokens = {}
if TOKENS.exists():
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))

cli = shutil.which("lark-cli") or "lark-cli"
print("lark-cli =", cli, "| only =", sorted(only) or "ALL")

for img in sorted(ASSETS.glob("*.png")):
    name = img.name
    if only and name not in only:
        continue
    # --only 指定的文件即使已有 token 也强制重传；其余文件仅在 --force 时重传
    if name in tokens and not force and name not in only:
        print("skip", name, tokens[name])
        continue
    rel = f"./assets/{name}"
    proc = subprocess.run(
        [cli, "slides", "+media-upload", "--file", rel, "--presentation", PPT_ID],
        cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = (proc.stdout or "") + (proc.stderr or "")
    try:
        # 找到第一个 { 开始的 JSON
        start = out.index("{")
        data = json.loads(out[start:])
        token = data["data"]["file_token"]
        tokens[name] = token
        TOKENS.write_text(json.dumps(tokens, ensure_ascii=False, indent=2), encoding="utf-8")
        print("OK", name, "->", token)
    except Exception as e:
        print("FAIL", name, e)
        print(out[:800])

print("\n=== tokens.json ===")
print(json.dumps(tokens, ensure_ascii=False, indent=2))
