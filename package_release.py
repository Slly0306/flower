# -*- coding: utf-8 -*-
"""
打包交付物（Windows 自带 Python 即可，无需第三方库）。

产出到“主项目目录”（本工程的上一级）：
  1) 花卉图像分类系统_完整工程_含数据集.zip
       含 data/raw 数据集、models 权重、outputs（含 checkpoints/曲线/实验/截图）、
       ppt_build 源码与素材、报告与 PPT、源码、README、启动脚本。约 280MB。
  2) 花卉图像分类系统_代码与模型_不含数据集.zip
       排除 data/raw 与 outputs/checkpoints，其余齐全，约 20MB，便于传输/代码评审。

统一排除：.venv、__pycache__、*.pyc、.git、outputs/uploads 临时上传图、
ppt_build/qa 离线 QA 中间图、capture_log*.txt 过程日志、已有 zip（避免嵌套）。

用法：
  .venv\\Scripts\\python.exe package_release.py            # 两个包都打
  .venv\\Scripts\\python.exe package_release.py --mode code
  .venv\\Scripts\\python.exe package_release.py --mode full
"""
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT.parent  # 主项目目录

EXCLUDE_DIR_NAMES = {".venv", "__pycache__", ".git", "uploads", "qa", ".idea", ".vscode"}
EXCLUDE_FILE_SUFFIX = {".pyc", ".pyo", ".tmp"}
EXCLUDE_FILE_PREFIX = ("capture_log",)
EXCLUDE_FILE_NAMES = {"Thumbs.db", ".DS_Store"}

# 精简包额外排除的路径片段（相对 ROOT，统一用 / 分隔）
SLIM_EXCLUDE_PARTS = ("data/raw/", "outputs/checkpoints/")

TOP_DIR = "FlowerClassificationSystem"


def rel_posix(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def should_include(rel: str, name: str, slim: bool) -> bool:
    parts = rel.split("/")
    if any(part in EXCLUDE_DIR_NAMES for part in parts[:-1]):
        return False
    if name in EXCLUDE_FILE_NAMES:
        return False
    if Path(name).suffix.lower() in EXCLUDE_FILE_SUFFIX:
        return False
    if name.startswith(EXCLUDE_FILE_PREFIX):
        return False
    if name.lower().endswith(".zip"):
        return False
    if slim and any(rel.startswith(part) for part in SLIM_EXCLUDE_PARTS):
        return False
    return True


def build(mode: str):
    slim = mode == "code"
    tag = "代码与模型_不含数据集" if slim else "完整工程_含数据集"
    out_zip = OUT_DIR / f"花卉图像分类系统_{tag}.zip"
    if out_zip.exists():
        out_zip.unlink()

    n_files = 0
    total = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file():
                continue
            rel = rel_posix(p)
            if not should_include(rel, p.name, slim):
                continue
            arc = f"{TOP_DIR}/{rel}"
            zf.write(p, arcname=arc)
            n_files += 1
            total += p.stat().st_size

    size_mb = out_zip.stat().st_size / 1024 / 1024
    print(f"[{mode}] {out_zip.name}")
    print(f"    files={n_files}  source={total/1024/1024:.1f}MB  zip={size_mb:.1f}MB")
    return out_zip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "code", "both"], default="both")
    args = ap.parse_args()
    if args.mode in ("full", "both"):
        build("full")
    if args.mode in ("code", "both"):
        build("code")
    print("DONE ->", OUT_DIR)
