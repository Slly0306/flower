# -*- coding: utf-8 -*-
"""
最终系统截图脚本（Playwright 驱动本机 Edge，2x 清晰度，统一 1440×900 视口）。
训练完成、并已加载最终权重后运行：
  python capture_all_shots.py            # 截取全部 5 个模块
  python capture_all_shots.py --only predict
产出同时写入 outputs/screenshots/ 与 ppt_build/assets/（文件名与 PPT/报告引用一致）：
  01_data.png 02_model.png 03_train.png 04_manage.png 05_predict.png
"""
import argparse
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SHOT = ROOT / "outputs" / "screenshots"
ASSETS = ROOT / "ppt_build" / "assets"
SHOT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BASE = "http://127.0.0.1:5000/#/"

# (视图, 文件名, 等待选择器, 额外等待ms)
VIEWS = [
    ("data", "01_data.png", ".sample-col", 900),
    ("model", "02_model.png", ".model-card", 900),
    ("train", "03_train.png", "canvas", 1800),
    ("manage", "04_manage.png", ".manage-grid, .model-file-row, table", 1300),
]


def save_both(page, name):
    p1 = SHOT / name
    page.screenshot(path=str(p1))
    shutil.copyfile(p1, ASSETS / name)
    print("saved", name, p1.stat().st_size // 1024, "KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="逗号分隔：data,model,train,manage,predict")
    ap.add_argument("--predict-class", default="sunflower")
    args = ap.parse_args()
    only = {x.strip() for x in args.only.split(",") if x.strip()}

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True, executable_path=EDGE,
            args=["--disable-gpu", "--no-first-run", "--disable-dev-shm-usage",
                  "--force-device-scale-factor=2"])
        page = browser.new_page(viewport={"width": 1440, "height": 900},
                               device_scale_factor=2)

        for view, name, sel, wait_ms in VIEWS:
            if only and view not in only:
                continue
            page.goto(BASE + view, wait_until="networkidle", timeout=60000)
            try:
                page.wait_for_selector(sel, timeout=15000)
            except Exception:
                print(f"[warn] {view} 等待 {sel} 超时，继续截图")
            page.wait_for_timeout(wait_ms)
            # 回到顶部，保证视口从页头开始
            page.evaluate("window.scrollTo(0,0)")
            page.wait_for_timeout(300)
            save_both(page, name)

        if (not only) or ("predict" in only):
            page.goto(BASE + "predict", wait_until="networkidle", timeout=60000)
            page.wait_for_selector(".sample-pick", timeout=20000)
            page.wait_for_timeout(700)
            cls = args.predict_class
            sel = f'.sample-pick[data-path*="{cls}"]'
            if page.locator(sel).count() == 0:
                sel = ".sample-pick"
            page.locator(sel).first.click()
            page.wait_for_selector("#resultCard", state="visible", timeout=30000)
            page.wait_for_function(
                "() => { const f=document.querySelectorAll('.top5-fill');"
                " return f.length===5 && Array.from(f).every(e=>parseFloat(e.dataset.w)>0); }",
                timeout=30000)
            page.wait_for_timeout(1500)
            try:
                print("TOP1:", page.locator("#resultClass").inner_text(),
                      page.locator("#resultClassEn").inner_text())
            except Exception:
                pass
            # 截图专用：临时给主区底部加留白，解除“结果卡是最后一个元素”导致的滚动上限，
            # 使“示例图片 + 预测结果/Top-5”能在 1440×900 视口内完整、无裁切地入镜（仅浏览器 DOM 临时改动）。
            page.evaluate(
                """() => {
                  const main = document.querySelector('.main');
                  if (main) main.style.paddingBottom = '320px';
                  const row = document.getElementById('samplePickRow');
                  if (!row) return;
                  const card = row.closest('.card') || row.parentElement;
                  const absTop = card.getBoundingClientRect().top + window.scrollY;
                  window.scrollTo({ top: Math.max(0, absTop - 18), behavior: 'instant' });
                }""")
            page.wait_for_timeout(800)
            save_both(page, "05_predict.png")

        browser.close()
        print("ALL DONE")


if __name__ == "__main__":
    main()
