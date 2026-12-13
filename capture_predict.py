# -*- coding: utf-8 -*-
"""
用 Playwright 驱动本机 Edge，截取「推理预测」页的真实 Top-5 结果（需交互点击示例）。
用法：
  python capture_predict.py [类别英文名，默认 sunflower]
产出（同一张图复制到两处）：
  outputs/screenshots/05_predict.png
  ppt_build/assets/05_predict.png
  outputs/screenshots/05_predict_card.png  （仅结果卡元素，备用）
注意：运行前请确保推理器已加载最终权重（POST /api/model-files/load {"filename":"_last_trained.pth"}）。
"""
import sys
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SHOT = ROOT / "outputs" / "screenshots"
ASSETS = ROOT / "ppt_build" / "assets"
SHOT.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)

CLASS = sys.argv[1] if len(sys.argv) > 1 else "sunflower"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
URL = "http://127.0.0.1:5000/#/predict"


def main():
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            executable_path=EDGE,
            args=["--disable-gpu", "--no-first-run", "--disable-dev-shm-usage",
                  "--force-device-scale-factor=2"],
        )
        page = browser.new_page(viewport={"width": 1440, "height": 900},
                               device_scale_factor=2)
        page.goto(URL, wait_until="networkidle", timeout=60000)
        # 等待示例图渲染
        page.wait_for_selector(".sample-pick", timeout=20000)
        page.wait_for_timeout(800)

        # 选择指定类别示例（data-path 含类别目录名），找不到则点第一个
        sel = f'.sample-pick[data-path*="{CLASS}"]'
        if page.locator(sel).count() == 0:
            print(f"[warn] 未找到 {CLASS} 示例，改用第一个")
            sel = ".sample-pick"
        page.locator(sel).first.click()
        print("clicked sample:", CLASS)

        # 等待结果卡出现且 Top5 条带宽度已设置
        page.wait_for_selector("#resultCard", state="visible", timeout=30000)
        page.wait_for_function(
            "() => { const f=document.querySelectorAll('.top5-fill');"
            " return f.length===5 && Array.from(f).every(e=>parseFloat(e.dataset.w)>0); }",
            timeout=30000)
        page.wait_for_timeout(1400)  # 等待 0.9s 条带过渡动画完成

        # 打印预测结果用于核对
        try:
            top1 = page.locator("#resultClass").inner_text()
            en = page.locator("#resultClassEn").inner_text()
            print("TOP1:", top1, "|", en)
            for i in range(5):
                name = page.locator(".top5-name").nth(i).inner_text()
                pct = page.locator(".top5-pct").nth(i).inner_text()
                print(f"  {i+1}. {name.strip()} {pct.strip()}")
        except Exception as e:
            print("read result failed:", e)

        # 1) 结果卡元素截图（备用，清晰）
        card_path = SHOT / "05_predict_card.png"
        page.locator("#resultCard").screenshot(path=str(card_path))
        print("saved card:", card_path)

        # 2) 视口截图：把结果卡滚动到视口偏上位置，保留上下文
        page.evaluate(
            "() => { const c=document.getElementById('resultCard');"
            " c.scrollIntoView({block:'start'}); window.scrollBy(0,-12); }")
        page.wait_for_timeout(700)
        vp = SHOT / "05_predict.png"
        page.screenshot(path=str(vp))
        shutil.copyfile(vp, ASSETS / "05_predict.png")
        print("saved viewport:", vp)

        browser.close()


if __name__ == "__main__":
    main()
