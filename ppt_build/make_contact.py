# -*- coding: utf-8 -*-
"""把 qa/qavNN.png 拼成两张 3 列总览图，便于整体版式 QA。"""
from PIL import Image, ImageDraw
from pathlib import Path

HERE = Path(__file__).resolve().parent
QA = HERE / "qa"
TW, TH = 560, 315          # 缩略图尺寸（16:9）
LABEL = 30
PAD = 14
COLS = 3

def sheet(nums, out):
    rows = (len(nums) + COLS - 1) // COLS
    W = COLS * TW + (COLS + 1) * PAD
    H = rows * (TH + LABEL) + (rows + 1) * PAD
    canvas = Image.new("RGB", (W, H), (235, 232, 226))
    d = ImageDraw.Draw(canvas)
    for i, n in enumerate(nums):
        r, c = divmod(i, COLS)
        x = PAD + c * (TW + PAD)
        y = PAD + r * (TH + LABEL + PAD)
        p = QA / f"qav{n:02d}.png"
        im = Image.open(p).convert("RGB")
        im = im.resize((TW, TH), Image.LANCZOS)
        canvas.paste(im, (x, y + LABEL))
        d.rectangle([x, y, x + TW, y + LABEL - 4], fill=(22, 41, 31))
        d.text((x + 8, y + 7), f"Slide {n:02d}", fill=(255, 255, 255))
        d.rectangle([x, y + LABEL, x + TW, y + LABEL + TH], outline=(180, 170, 155), width=1)
    canvas.save(QA / out, quality=90)
    print(out, canvas.size)

sheet(list(range(1, 10)), "contact_A.png")
sheet(list(range(10, 18)), "contact_B.png")
print("CONTACT DONE")
