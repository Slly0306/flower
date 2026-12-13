# -*- coding: utf-8 -*-
"""离线渲染指定页 XML 为 PNG 到 qa/ 目录，用于本地版式 QA（不带 --presentation）。
用法：python qa_render.py 11 12 15
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
cli = shutil.which("lark-cli") or "lark-cli"
nums = [int(x) for x in sys.argv[1:]] or [11]

for n in nums:
    xml_name = f"slide_{n:02d}.xml"
    out_name = f"qav{n:02d}"
    proc = subprocess.run(
        [cli, "slides", "+screenshot",
         "--content", f"@./slides/{xml_name}",
         "--output-name", out_name,
         "--output-dir", "./qa/"],
        cwd=str(HERE), capture_output=True, text=True,
        encoding="utf-8", errors="replace")
    print(f"===== slide {n:02d} rc={proc.returncode} =====")
    out = (proc.stdout or "") + (proc.stderr or "")
    print(out[-900:])
