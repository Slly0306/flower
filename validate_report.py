# -*- coding: utf-8 -*-
"""最终报告 docx 结构与数据一致性校验。"""
import re
from pathlib import Path
from docx import Document

root = Path(__file__).resolve().parent
doc = Document(root / "项目报告.docx")

paras = [p.text for p in doc.paragraphs]
full = "\n".join(paras)
# 表格内文本也并入
table_text = []
for t in doc.tables:
    for row in t.rows:
        table_text.append(" | ".join(c.text for c in row.cells))
alltext = full + "\n" + "\n".join(table_text)

print("段落数:", len(paras), "| 表格数:", len(doc.tables),
      "| 内嵌图片数:", len(doc.inline_shapes))

bad = ["将在训练完成后", "将在运行 experiments", "［图缺失", "[图缺失", "None", "nan",
       "TODO", "占位", "待生成", "对比实验将在", "消融实验将在"]
hits = [b for b in bad if b in alltext]
print("占位/异常命中:", hits if hits else "无")

must = ["72.60", "74.88", "0.7254", "65.94", "61.46", "87.46", "88.08",
        "4.48", "22.14", "0.62", "89.98", "90.91", "1.31", "2.23", "11.18",
        "4317", "3022", "649", "646"]
missing = [m for m in must if m not in alltext]
print("关键数字缺失:", missing if missing else "无（全部命中）")

print("\n--- 6.5 对比结论段 ---")
for p in paras:
    if "依次为" in p:
        print(p)
print("\n--- 6.6 消融结论段 ---")
for p in paras:
    if "差值为" in p:
        print(p)

print("\n--- 实验相关表格 ---")
for ti, t in enumerate(doc.tables):
    head = " | ".join(c.text for c in t.rows[0].cells)
    if any(k in head for k in ("模型", "配置")):
        print(f"[表{ti}] {head}")
        for r in t.rows[1:]:
            print("   ", " | ".join(c.text for c in r.cells))

# 检查是否有明显的英文豆腐块（替换字符）
print("\n替换字符 U+FFFD 数量:", alltext.count("\ufffd"))
print("VALIDATE DONE")
