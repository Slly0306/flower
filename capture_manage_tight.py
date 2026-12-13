# -*- coding: utf-8 -*-
"""
紧凑重拍「模型管理」页：按主区最后一张卡片/最后一行模型的实际底边设定视口高度，
消除 1440×900 下的底部空白；2x 清晰度，同时写入 outputs/screenshots 与 ppt_build/assets。
"""
import shutil
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SHOT = ROOT / "outputs" / "screenshots"
ASSETS = ROOT / "ppt_build" / "assets"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
URL = "http://127.0.0.1:5000/#/manage"
NAME = "04_manage.png"

with sync_playwright() as p:
    browser = p.chromium.launch(
        headless=True, executable_path=EDGE,
        args=["--disable-gpu", "--no-first-run", "--disable-dev-shm-usage",
              "--force-device-scale-factor=2"])
    page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
    page.goto(URL, wait_until="networkidle", timeout=60000)
    try:
        page.wait_for_selector(".model-row", timeout=15000)
    except Exception as e:
        print("[warn] .model-row wait:", str(e)[:160])
    page.wait_for_timeout(1500)
    page.evaluate("window.scrollTo(0,0)")
    page.wait_for_timeout(300)

    metrics = page.evaluate(
        """() => {
          let bottom = 0;
          document.querySelectorAll('.main .card').forEach(c => {
            const r = c.getBoundingClientRect();
            bottom = Math.max(bottom, r.bottom + window.scrollY);
          });
          const rows = document.querySelectorAll('.model-row');
          if (rows.length) {
            const last = rows[rows.length - 1].getBoundingClientRect();
            bottom = Math.max(bottom, last.bottom + window.scrollY + 28);
          }
          return {
            bottom, rows: rows.length,
            cards: document.querySelectorAll('.main .card').length,
            text: (document.querySelector('.main') ? document.querySelector('.main').innerText : '').slice(0, 140)
          };
        }""")
    print("metrics:", metrics)
    height = int(min(900, max(640, metrics["bottom"] + 24)))
    print("set viewport height =", height)
    page.set_viewport_size({"width": 1440, "height": height})
    page.wait_for_timeout(700)
    page.evaluate("window.scrollTo(0,0)")
    page.wait_for_timeout(300)

    p1 = SHOT / NAME
    page.screenshot(path=str(p1))
    shutil.copyfile(p1, ASSETS / NAME)
    print("saved", p1, p1.stat().st_size // 1024, "KB",
          "viewport", page.evaluate("() => [window.innerWidth, window.innerHeight]"))
    browser.close()
print("DONE")
