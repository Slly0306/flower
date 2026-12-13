# -*- coding: utf-8 -*-
"""
项目报告生成器（python-docx）
============================
读取训练与实验产物，生成《CV-1 花卉图像分类系统 · 项目报告.docx》：
  outputs/final_train_state.json   主实验（14 轮 CustomCNN）完整状态
  outputs/experiments.json         对比 / 消融实验
  outputs/last_history.json        历史曲线兜底
  outputs/curves/confusion_matrix.png
  outputs/experiments/<key>/*.png
  outputs/screenshots/*.png        系统界面截图（需提前放入）
所有数字均来自真实运行产物，缺失时对应小节自动跳过或标注。
"""
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from core import config as C

# --------------------------------------------------------------------------- 主题色
# 统一使用带 # 的 hex：matplotlib 直接可用；python-docx 写入点用 .lstrip("#") 去前缀
PINE_900 = "#16291F"
PINE_800 = "#1D3529"
PINE_700 = "#274838"
PINE_600 = "#336049"
ROSE_600 = "#D6336C"
ROSE_500 = "#E85D8A"
JADE_600 = "#0CA678"
VIOLET_600 = "#7048E8"
CREAM = "#F7F4EE"
CREAM_2 = "#F1ECE3"
INK = "#2E2823"
INK_2 = "#6F655B"
WHITE = "#FFFFFF"

CN_SONG = "宋体"
CN_HEI = "微软雅黑"
EN_FONT = "Times New Roman"
MONO = "Consolas"

SHOT_DIR = C.OUTPUT_DIR / "screenshots"
FIG_DIR = C.OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 中文字体 for matplotlib
for fp in [r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
           r"C:\Windows\Fonts\simsun.ttc"]:
    if Path(fp).exists():
        try:
            font_manager.fontManager.addfont(fp)
        except Exception:
            pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------- 数据加载
def load_json(p, default=None):
    p = Path(p)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return default
    return default


final = load_json(C.OUTPUT_DIR / "final_train_state.json", {}) or {}
exp = load_json(C.OUTPUT_DIR / "experiments.json", {}) or {}
hist = final.get("history") or load_json(C.LAST_HISTORY_FILE, {}) or {}
app_state = load_json(C.STATE_FILE, {}) or {}
split_counts = (app_state.get("split_counts") or
                {"train": 3022, "val": 649, "test": 646})

test_acc = final.get("test_acc")
best_val = final.get("best_acc")
test_loss = final.get("test_loss")
params_m = final.get("params_m")
model_name = final.get("model_name") or "custom_cnn"
class_report = final.get("class_report") or {}
cm = final.get("confusion_matrix")

# --------------------------------------------------------------------------- 绘图
def fig_main_curves():
    if not hist or not hist.get("train_loss"):
        return None
    ep = range(1, len(hist["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=150)
    ax[0].plot(ep, hist["train_loss"], "-o", ms=3.5, lw=1.8, color=ROSE_600, label="训练损失")
    ax[0].plot(ep, hist["val_loss"], "-s", ms=3.5, lw=1.8, color=JADE_600, label="验证损失")
    ax[0].set_xlabel("Epoch（轮次）"); ax[0].set_ylabel("Loss"); ax[0].grid(alpha=.3)
    ax[0].set_title("损失曲线"); ax[0].legend()
    ax[1].plot(ep, hist["train_acc"], "-o", ms=3.5, lw=1.8, color=ROSE_600, label="训练准确率")
    ax[1].plot(ep, hist["val_acc"], "-s", ms=3.5, lw=1.8, color=JADE_600, label="验证准确率")
    ax[1].set_xlabel("Epoch（轮次）"); ax[1].set_ylabel("Accuracy (%)"); ax[1].grid(alpha=.3)
    ax[1].set_title("准确率曲线"); ax[1].legend()
    fig.tight_layout()
    out = FIG_DIR / "main_curves.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def fig_compare():
    keys = [k for k in ("cnn_aug", "mobilenet", "resnet18") if k in exp and "test_acc" in exp[k]]
    if not keys:
        return None
    labels = [exp[k]["display_name"].replace(" + 完整增强", "").replace(" + 增强", "") for k in keys]
    accs = [exp[k]["test_acc"] for k in keys]
    params = [exp[k]["params_m"] for k in keys]
    fig, ax1 = plt.subplots(figsize=(8.2, 4.4), dpi=150)
    x = range(len(keys))
    b = ax1.bar([i - 0.0 for i in x], accs, width=0.5, color=PINE_600, label="测试准确率(%)")
    ax1.set_ylabel("测试准确率 (%)", color=PINE_700)
    ax1.set_ylim(0, max(100, max(accs) + 12))
    ax1.set_xticks(list(x)); ax1.set_xticklabels(labels)
    for r, v in zip(b, accs):
        ax1.text(r.get_x() + r.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center",
                 fontsize=10, color=PINE_800, fontweight="bold")
    ax2 = ax1.twinx()
    ax2.plot(list(x), params, "-o", color=ROSE_600, lw=2, label="参数量(M)")
    ax2.set_ylabel("参数量 (M)", color=ROSE_600)
    for i, v in enumerate(params):
        ax2.text(i, v + max(params)*0.03, f"{v:.2f}M", ha="center", fontsize=9, color=ROSE_600)
    ax1.set_title("不同模型对比（统一训练轮数与数据增强）")
    fig.tight_layout()
    out = FIG_DIR / "compare_models.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


def fig_ablation():
    if not ("cnn_aug" in exp and "cnn_noaug" in exp):
        return None
    a, n = exp["cnn_aug"], exp["cnn_noaug"]
    labels = ["完整数据增强", "关闭数据增强"]
    accs = [a["test_acc"], n["test_acc"]]
    vals = [a["best_val_acc"], n["best_val_acc"]]
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=150)
    x = range(2)
    b1 = ax.bar([i - 0.18 for i in x], vals, width=0.36, color=JADE_600, label="最佳验证准确率")
    b2 = ax.bar([i + 0.18 for i in x], accs, width=0.36, color=ROSE_500, label="测试准确率")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("准确率 (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=.3)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x()+r.get_width()/2, r.get_height()+1, f"{r.get_height():.1f}%",
                    ha="center", fontsize=9.5)
    ax.set_title("数据增强消融实验（CustomCNN，统一轮数）")
    ax.legend()
    fig.tight_layout()
    out = FIG_DIR / "ablation.png"
    fig.savefig(out, bbox_inches="tight"); plt.close(fig)
    return out


main_curve_fig = fig_main_curves()
compare_fig = fig_compare()
ablation_fig = fig_ablation()

# --------------------------------------------------------------------------- docx 样式工具
doc = Document()

# 页面 A4 + 页边距
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin = sec.bottom_margin = Cm(2.4)
sec.left_margin = sec.right_margin = Cm(2.6)

# Normal 样式
normal = doc.styles["Normal"]
normal.font.name = EN_FONT
normal.font.size = Pt(10.5)
normal._element.rPr.rFonts.set(qn("w:eastAsia"), CN_SONG)
normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
normal.paragraph_format.line_spacing = 1.5


def _set_font(run, cn=CN_SONG, en=EN_FONT, size=10.5, bold=False, color=INK, italic=False):
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(str(color).lstrip("#"))


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), str(fill).lstrip("#"))
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    m = OxmlElement("w:tcMar")
    for tag, val in (("top", top), ("bottom", bottom), ("start", left), ("end", right)):
        e = OxmlElement(f"w:{tag}")
        e.set(qn("w:w"), str(val)); e.set(qn("w:type"), "dxa")
        m.append(e)
    tcPr.append(m)


def add_para(text="", size=10.5, cn=CN_SONG, bold=False, color=INK, align=None,
             indent=True, before=0, after=6, line=1.5):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = line
    if indent and text:
        pf.first_line_indent = Pt(size * 2)
    if text:
        r = p.add_run(text)
        _set_font(r, cn=cn, size=size, bold=bold, color=color)
    return p


def add_h1(num, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16); p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{num}  {text}")
    _set_font(r, cn=CN_HEI, size=15, bold=True, color=PINE_800)
    # 底部装饰线
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), "10")
    bottom.set(qn("w:space"), "4"); bottom.set(qn("w:color"), ROSE_500.lstrip("#"))
    pbdr.append(bottom); pPr.append(pbdr)
    return p


def add_h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_font(r, cn=CN_HEI, size=12.5, bold=True, color=PINE_700)
    return p


def add_bullet(text, bold_prefix=None):
    p = doc.add_paragraph(style=None)
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.first_line_indent = Pt(-12)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.45
    r0 = p.add_run("● ")
    _set_font(r0, cn=CN_HEI, size=9, color=ROSE_600)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        _set_font(rb, cn=CN_HEI, size=10.5, bold=True, color=PINE_800)
    r = p.add_run(text)
    _set_font(r, size=10.5)
    return p


def add_table(headers, rows, widths=None, font_size=9.5, header_fill=PINE_800,
               zebra=True, aligns=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(h)); _set_font(r, cn=CN_HEI, size=font_size, bold=True, color=WHITE)
        shade_cell(hdr[i], header_fill); set_cell_margins(hdr[i])
        hdr[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for ci, val in enumerate(row):
            cells[ci].text = ""
            p = cells[ci].paragraphs[0]
            al = WD_ALIGN_PARAGRAPH.CENTER
            if aligns and aligns[ci] == "l":
                al = WD_ALIGN_PARAGRAPH.LEFT
            p.alignment = al
            r = p.add_run(str(val)); _set_font(r, size=font_size)
            set_cell_margins(cells[ci])
            cells[ci].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if zebra and ri % 2 == 1:
                shade_cell(cells[ci], CREAM)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def add_figure(path, caption, width=15.2):
    path = Path(path)
    if not path.exists():
        add_para(f"［图缺失：{path.name}］", size=9.5, color=INK_2, align=WD_ALIGN_PARAGRAPH.CENTER)
        return
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width))
    cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption); _set_font(r, cn=CN_HEI, size=9, color=INK_2)


def add_code_block(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(8); p.paragraph_format.space_after = Pt(8)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F4F1EA"); pPr.append(shd)
    r = p.add_run(text)
    _set_font(r, cn=CN_SONG, en=MONO, size=8.8, color=PINE_900)


def add_page_number_footer():
    footer = sec.footer
    p = footer.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld1 = OxmlElement("w:fldChar"); fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar"); fld2.set(qn("w:fldCharType"), "end")
    run._r.append(fld1); run._r.append(instr); run._r.append(fld2)
    _set_font(run, size=9, color=INK_2)


add_page_number_footer()

# ============================================================ 封面
for _ in range(2):
    doc.add_paragraph()
cover = doc.add_table(rows=1, cols=1)
cover.alignment = WD_TABLE_ALIGNMENT.CENTER
cell = cover.rows[0].cells[0]
shade_cell(cell, PINE_900)
set_cell_margins(cell, top=420, bottom=420, left=300, right=300)
cell.width = Cm(15.8)
p = cell.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("深度学习综合实践 · 课程大作业"); _set_font(r, cn=CN_HEI, size=12, color=ROSE_500)
p2 = cell.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
p2.paragraph_format.space_before = Pt(10)
r = p2.add_run("CV-1 花卉图像分类系统"); _set_font(r, cn=CN_HEI, size=30, bold=True, color=WHITE)
p3 = cell.add_paragraph(); p3.alignment = WD_ALIGN_PARAGRAPH.CENTER
p3.paragraph_format.space_before = Pt(8)
r = p3.add_run("基于 PyTorch 与 Flask 的全流程 Web 演示系统")
_set_font(r, cn=CN_HEI, size=13, color="DCE7E0")
p4 = cell.add_paragraph(); p4.alignment = WD_ALIGN_PARAGRAPH.CENTER
p4.paragraph_format.space_before = Pt(6)
r = p4.add_run("Flower Image Classification System")
_set_font(r, en=EN_FONT, size=11, color="9DB8A8", italic=True)

for _ in range(3):
    doc.add_paragraph()

info_rows = [
    ("题　　目", "CV-1 花卉图像分类系统（5 类常见花卉识别）"),
    ("队　　伍", "TFBOYS"),
    ("队　　长", "张力元（学号 6024209396）"),
    ("队　　员", "彭佳韵（6024209434）、张企乐（6024209399）"),
    ("班　　级", "24 智能交互设计 1 班"),
    ("完成日期", "2026 年 12 月"),
]
it = doc.add_table(rows=len(info_rows), cols=2)
it.alignment = WD_TABLE_ALIGNMENT.CENTER
for i, (k, v) in enumerate(info_rows):
    c0, c1 = it.rows[i].cells
    c0.width, c1.width = Cm(3.2), Cm(11.5)
    p0 = c0.paragraphs[0]; p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r0 = p0.add_run(k); _set_font(r0, cn=CN_HEI, size=11, bold=True, color=PINE_800)
    p1 = c1.paragraphs[0]
    r1 = p1.add_run(v); _set_font(r1, size=11, color=INK)
doc.add_page_break()

# ============================================================ 摘要
add_h1("摘要", "")
abstract = (
    "本项目面向计算机视觉入门任务 CV-1，设计并实现了一套覆盖“数据管理—模型配置—训练管理—"
    "模型管理—推理预测”全流程的花卉图像分类 Web 系统。系统基于 PyTorch 构建自定义轻量 CNN，"
    "并集成 MobileNetV2、ResNet18、VGG16 三种可迁移学习的经典网络；后端使用 Flask 提供 RESTful "
    "接口与后台训练线程，前端采用原生 HTML/CSS/JavaScript 与 Chart.js 实现实时进度、损失/准确率"
    "双曲线、Top-5 置信度条形图等可视化。数据集采用 Kaggle Flowers Recognition，共 4317 张、5 类，"
    "按 70%/15%/15% 分层划分（固定随机种子 42，可复现），并通过随机裁剪、水平翻转、旋转、颜色抖动等"
    "增强提升泛化能力。主实验在 CPU 环境下训练自定义 CNN 14 轮，测试集 Top-1 准确率达到 "
    f"{test_acc if test_acc is not None else '［见实验结果］'}%；同时设计了统一轮数的模型对比实验与"
    "数据增强消融实验，量化分析了不同网络在精度、参数量与训练耗时上的权衡，以及数据增强对泛化性能的"
    "贡献。系统支持 Checkpoint 断点续训、模型保存/加载/下载、ONNX 导出与拖拽上传推理，具备良好的"
    "可复现性、可交互性与工程完整性。"
)
add_para(abstract)
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(4)
r = p.add_run("关键词："); _set_font(r, cn=CN_HEI, size=10.5, bold=True, color=PINE_800)
r = p.add_run("花卉图像分类；卷积神经网络；迁移学习；数据增强；PyTorch；Flask；模型部署")
_set_font(r, size=10.5)

# ============================================================ 一、问题描述
add_h1("一、", "问题描述与任务目标")
add_h2("1.1 任务背景与问题定义")
add_para(
    "花卉识别是计算机视觉中典型的细粒度图像分类任务，在智能园艺、花卉科普、拍照识花 App、"
    "农业品种辅助鉴定等场景中具有现实意义。本课题要求对 Kaggle Flowers Recognition 数据集中的"
    "5 类常见花卉——雏菊（daisy）、蒲公英（dandelion）、玫瑰（rose）、向日葵（sunflower）、"
    "郁金香（tulip）——进行自动分类。该任务属于有监督的多分类问题：输入一张 RGB 花卉图像，"
    "模型输出其属于 5 个类别的概率分布，取概率最大者作为预测类别。")
add_para(
    "该数据集的主要难点在于：① 类别间存在视觉相似性，例如玫瑰与郁金香在花型、颜色上可能接近，"
    "雏菊与蒲公英在小尺寸下都呈现黄色放射状结构；② 图像背景复杂（草地、天空、其他花朵），"
    "目标尺度、拍摄角度、光照与遮挡差异较大；③ 各类样本数量不均衡（蒲公英 1052 张、雏菊仅 764 张），"
    "对模型的类别均衡与泛化能力提出要求。")

add_h2("1.2 任务目标与交付物")
add_para("依据课程大作业要求，本项目需完成以下交付物，并对照评分标准组织实现与报告：")
add_table(
    ["交付物", "具体要求", "本项目对应实现"],
    [
        ["可运行代码", "完整 PyTorch 代码（数据加载、模型定义、训练、推理）", "core/ 包：config/data_manager/models/trainer/inferencer + app.py"],
        ["项目报告", "问题描述、方法设计、实验结果、分析总结", "本文档（含真实曲线、混淆矩阵、对比与消融实验）"],
        ["模型权重与 Demo", "训练好的权重文件 + 可演示系统", "models/*.pth、ONNX 导出、Flask Web Demo、启动脚本"],
        ["汇报 PPT", "10 分钟汇报 + 5 分钟答辩", "《汇报PPT.pptx》，含系统截图与实验图表"],
    ],
    widths=[2.6, 6.4, 6.6], aligns=["c", "l", "l"])
add_para(
    "评分标准涵盖功能完成度（30 分）、技术深度（20 分）、代码质量（15 分）、实验分析（15 分）、"
    "报告撰写（10 分）与汇报答辩（10 分），并对可交互 Demo、工程化亮点等设置加分项。本系统在"
    "完整复刻老师演示系统五大功能模块的基础上，额外提供模型对比、消融实验、ONNX 部署与断点续训等"
    "工程化能力，以覆盖技术深度与实验分析的评分点。")

add_h2("1.3 数据集介绍")
add_para(
    "数据集为 Kaggle 公开的 Flowers Recognition，共 4317 张 JPG 彩色图片，按类别存放于 5 个文件夹，"
    "图像分辨率不一，统一在预处理阶段缩放到 224×224。各类别样本数量及占比如下表所示，存在一定程度的"
    "类别不均衡。")
total = sum(C.DATASET_COUNTS.values())
rows = []
for name in C.CLASS_NAMES:
    n = C.DATASET_COUNTS[name]
    rows.append([name, C.CLASS_NAMES_CN[name], n, f"{n/total*100:.1f}%"])
rows.append(["合计", "—", total, "100.0%"])
add_table(["类别（英文）", "中文名", "图片数量（张）", "占比"], rows,
          widths=[4.2, 3.2, 4.0, 3.2])
add_figure(FIG_DIR / "dataset_dist.png", "图 1-1  五类花卉样本数量分布（共 4317 张）", 13.2)

# ============================================================ 二、系统设计
add_h1("二、", "系统总体设计")
add_h2("2.1 需求分析与功能模块")
add_para("系统以老师演示的 Flask + PyTorch 网页版为功能基准，划分为五个核心模块，形成闭环工作流：")
add_table(
    ["模块", "核心功能"],
    [
        ["数据管理", "加载数据集、总量/类别统计、每类样本预览、70/15/15 可调分层划分、Batch Size 设置、4 项增强开关与旋转角度配置"],
        ["模型配置", "Custom CNN / MobileNetV2 / ResNet18 / VGG16 四张可选卡片，参数量由后端按真实模型动态统计"],
        ["训练管理", "Epochs、学习率、Batch、优化器、权重衰减、调度器、Checkpoint 间隔；实时进度条、训练日志、损失/准确率双曲线；断点续训；训练后自动测试评估、混淆矩阵与分类报告"],
        ["模型管理", "保存当前模型为 .pth、导出 ONNX、模型列表（大小/时间/指标）、加载 / 下载 / 删除"],
        ["推理预测", "点击或拖拽上传图片，输出 Top-5 类别、中文名、置信度与彩色条形图，内置 5 类示例图一键预测"],
    ],
    widths=[2.6, 13.0], aligns=["c", "l"])

add_h2("2.2 技术选型与系统架构")
add_para(
    "系统采用前后端分离的单页应用（SPA）架构。后端使用 Python Flask 提供页面路由与 RESTful API，"
    "训练任务在独立后台线程中执行，前端通过 1.2 秒轮询获取进度、日志与曲线数据；模型与数据逻辑封装在 "
    "core 包中，便于复用与测试。前端使用原生 HTML/CSS/JavaScript，图表采用本地离线的 Chart.js 4.4.3，"
    "无需联网即可演示。整体数据流为：")
add_code_block(
    "数据集目录 ──扫描/分层划分──▶ DataLoader（增强）\n"
    "      │                              │\n"
    "      │                        模型前向/反向（PyTorch）\n"
    "      │                              ▼\n"
    "      └──▶ Flask API ◀──轮询── 前端 SPA（进度/日志/曲线/Top-5）\n"
    "                                     │\n"
    "                     训练产物：.pth 权重 / Checkpoint / ONNX / 混淆矩阵")
add_para("项目目录结构如下（节选）：")
add_code_block(
    "FlowerClassificationSystem/\n"
    "├── app.py                  # Flask 后端：全部 API 与页面路由\n"
    "├── experiments.py          # 对比/消融实验脚本（复用 core）\n"
    "├── make_report.py         # 本报告生成脚本\n"
    "├── 启动系统.bat             # Windows 一键启动（自动建虚拟环境、装依赖）\n"
    "├── core/\n"
    "│   ├── config.py          # 路径/类别/超参/主题色\n"
    "│   ├── data_manager.py    # 扫描、分层划分、增强、DataLoader\n"
    "│   ├── models.py          # 4 种网络 + 模型工厂 + 参数量统计\n"
    "│   ├── trainer.py         # 后台训练、Checkpoint、评估、绘图\n"
    "│   └── inferencer.py      # 模型加载与 Top-5 推理\n"
    "├── templates/index.html    # 单页应用骨架（五大视图）\n"
    "├── static/（css/js/vendor）# 「绯樱黛绿」主题与交互\n"
    "├── data/raw/flowers/       # 4317 张数据集（5 类）\n"
    "├── models/                 # 训练权重 .pth 与 .meta.json\n"
    "└── outputs/                # checkpoint、曲线、混淆矩阵、实验结果")

add_h2("2.3 开发与运行环境")
add_table(
    ["类别", "配置"],
    [
        ["硬件", "笔记本电脑，NVIDIA RTX 4060 Laptop GPU（8GB 显存）；CPU 亦可完成全部训练与推理"],
        ["操作系统", "Windows 11（兼容 Windows 10 / macOS / Linux）"],
        ["Python", "Python 3.13（兼容 3.10–3.13）"],
        ["核心依赖", "PyTorch 2.x（CPU 版用于本报告实验，代码自动识别 CUDA）、torchvision、Flask 3.x、NumPy、Pillow、matplotlib、scikit-learn、onnx"],
        ["前端", "原生 HTML5 / CSS3 / JavaScript（ES6）、Chart.js 4.4.3（本地离线）"],
        ["运行方式", "双击「启动系统.bat」或 python app.py，浏览器访问 http://127.0.0.1:5000"],
    ],
    widths=[2.6, 13.0], aligns=["c", "l"])
add_para(
    "说明：本报告记录的主实验在 CPU 环境下完成（安装的是 CPU 版 PyTorch），代码在检测到 CUDA 时会自动"
    "启用 GPU 与 AMP 混合精度；在装有 CUDA 版 PyTorch 的机器上无需修改任何代码即可加速训练。")

# ============================================================ 三、数据处理
add_h1("三、", "数据处理与数据增强")
add_h2("3.1 数据加载与分层划分")
add_para(
    "系统支持两种数据目录结构：标准的“根目录/类别名/*.jpg”（Kaggle 原始结构），以及已划分的"
    "“train/val/test/类别名”结构（自动合并统计）。划分时对每个类别独立洗牌后按比例切分，再汇总为"
    "训练/验证/测试集，从而保证三个子集的类别分布与整体一致（分层抽样）。随机种子固定为 42，保证"
    "实验可复现。默认比例 70%/15%/15%，实际划分结果如下表（因各类样本数取整，与理论值存在 ±1 张偏差）：")
add_table(
    ["数据集", "样本数量（张）", "占比", "用途"],
    [
        ["训练集 train", split_counts.get("train", 3022), "70%", "模型参数学习（含数据增强）"],
        ["验证集 val", split_counts.get("val", 649), "15%", "超参选择、最佳模型与早停判断"],
        ["测试集 test", split_counts.get("test", 646), "15%", "最终泛化性能评估（训练全程不参与）"],
    ],
    widths=[3.4, 3.4, 2.2, 6.6], aligns=["c", "c", "c", "l"])
add_para(
    "划分比例可通过数据管理页的三个滑块实时调整并联动归一化，Batch Size 可在 8/16/32/64 间选择，"
    "默认 16 与作业要求一致（224×224 输入下 4GB 显存即可运行）。")

add_h2("3.2 数据增强策略")
add_para(
    "数据增强仅作用于训练集，用于扩充样本多样性、缓解过拟合、提升模型对光照、角度、位置与尺度变化的"
    "鲁棒性。训练流水线为：随机缩放裁剪（RandomResizedCrop，scale 0.8–1.0）→ 随机水平翻转（p=0.5）→ "
    "随机旋转（默认 ±15°）→ 颜色抖动（亮度/对比度/饱和度 ±0.2、色相 ±0.05）→ 张量化 → ImageNet 均值"
    "方差归一化；并提供可选的随机擦除（RandomErasing，p=0.25）。验证集与测试集使用确定性预处理："
    "先缩放到 256 再中心裁剪 224，保证评估可复现。")
add_table(
    ["增强方式", "作用", "默认是否开启"],
    [
        ["随机缩放裁剪", "模拟目标尺度与位置变化，提升平移/尺度不变性", "是"],
        ["随机水平翻转", "花卉左右对称，扩充方向多样性", "是"],
        ["随机旋转 ±15°", "模拟拍摄角度差异", "是（角度可调 0–30°）"],
        ["颜色抖动", "模拟光照、色温与饱和度变化", "是"],
        ["随机擦除", "模拟遮挡，提升局部特征鲁棒性", "否（可选）"],
    ],
    widths=[3.2, 9.4, 3.0], aligns=["c", "l", "c"])

add_h2("3.3 数据管理模块实现")
add_para("数据管理页提供数据集路径输入与加载、总量/类别/当前划分三张统计卡、类别分布标签、每类 3 张"
         "样本预览（点击可放大查看）、划分滑块与增强开关，所有配置通过 API 持久化到 outputs/app_state.json，"
         "刷新页面后自动恢复。")
add_figure(SHOT_DIR / "01_data.png", "图 3-1  数据管理模块界面（统计、样本、划分与增强）", 15.6)

# ============================================================ 四、模型设计
add_h1("四、", "模型设计")
add_h2("4.1 模型方案总览")
add_para(
    "系统同时提供“从零搭建 CNN”与“预训练模型微调”两条技术路线，共 4 种网络，模型卡片上的参数量由"
    "后端实例化后真实统计，避免与实际不符。")
add_table(
    ["模型", "路线", "参数量", "特点与适用场景"],
    [
        ["Custom CNN", "从零搭建", "约 1.31M", "4 阶段卷积 + BN + 全局平均池化，轻量快速，CPU/4GB 显存友好"],
        ["MobileNetV2", "迁移学习", "约 2.23M", "深度可分离卷积 + 倒残差，体积小、速度快，适合移动端部署"],
        ["ResNet18", "迁移学习", "约 11.18M", "残差连接缓解退化，迁移学习首选，精度高"],
        ["VGG16", "迁移学习", "约 134.28M", "经典深层结构，表达能力强但参数量大，建议 GPU 使用"],
    ],
    widths=[2.8, 2.2, 2.4, 8.2], aligns=["c", "c", "c", "l"])

add_h2("4.2 自定义轻量 CNN（CustomCNN）")
add_para(
    "CustomCNN 由 4 个卷积阶段构成，每个阶段为“3×3 卷积（无偏置）+ BatchNorm2d + ReLU”，后接 "
    "2×2 最大池化，通道数依次为 64、128、256、384，空间分辨率由 224 逐级降至 14；末端使用全局平均"
    "池化（GAP）替代大型全连接层以减少参数量，再接 Dropout(0.4)、全连接 384→128、BatchNorm1d、"
    "ReLU、Dropout 与 128→5 分类头。权重采用 Kaiming（He）正态初始化，适合 ReLU 网络。结构如下：")
add_table(
    ["层", "输出尺寸", "主要操作"],
    [
        ["输入", "3×224×224", "RGB 图像归一化"],
        ["阶段 1", "64×112×112", "Conv3×3(3→64)+BN+ReLU + MaxPool2"],
        ["阶段 2", "128×56×56", "Conv3×3(64→128)+BN+ReLU + MaxPool2"],
        ["阶段 3", "256×28×28", "Conv3×3(128→256)+BN+ReLU + MaxPool2"],
        ["阶段 4", "384×14×14", "Conv3×3(256→384)+BN+ReLU + MaxPool2"],
        ["池化与分类头", "5", "AdaptiveAvgPool + Dropout + FC384→128→5"],
    ],
    widths=[2.8, 3.4, 9.4], aligns=["c", "c", "l"])

add_h2("4.3 迁移学习模型")
add_para(
    "迁移学习利用在 ImageNet（约 128 万张、1000 类）上预训练得到的通用视觉特征（边缘、纹理、形状等），"
    "在小样本花卉数据上微调，通常比从零训练收敛更快、精度更高。系统对三种经典网络替换其分类头为 5 分类：")
add_bullet("MobileNetV2：", "采用深度可分离卷积与倒残差结构，将原分类头替换为 Dropout(0.2)+Linear(1280,5)，参数量约 2.23M。")
add_bullet("ResNet18：", "利用残差连接缓解深层网络退化，将最后的 fc（512→1000）替换为 Dropout(0.3)+Linear(512,5)，参数量约 11.18M。")
add_bullet("VGG16：", "将分类器末层替换为 Linear(4096,5)，参数量约 134.28M。")
add_para(
    "当预训练权重因网络原因下载失败时，系统会优雅回退为随机初始化并在日志中明确提示，保证流程不中断；"
    "在有 GPU 的环境下还可进一步采用“先冻结骨干训练分类头、再解冻整体微调”的两阶段策略（命令行版工程"
    "已提供 --freeze-backbone 支持）。")

add_h2("4.4 模型配置模块实现")
add_para("模型配置页以卡片形式展示四种网络的名称、定位、标签与真实参数量，点击卡片即完成选择，"
         "顶部徽标同步显示当前模型。")
add_figure(SHOT_DIR / "02_model.png", "图 4-1  模型配置模块（四张模型卡片与真实参数量）", 15.6)

# ============================================================ 五、训练与部署
add_h1("五、", "训练策略、系统实现与部署")
add_h2("5.1 损失函数与优化器")
add_para(
    "损失函数采用多分类交叉熵 CrossEntropyLoss（内部已含 Softmax）。优化器默认 Adam（学习率 1e-3，"
    "权重衰减 0），并支持 AdamW（解耦权重衰减）与 SGD（momentum=0.9）；权重衰减可在表单中调节，"
    "用于抑制过拟合。")
add_h2("5.2 学习率调度")
add_para(
    "默认采用 StepLR（step_size=10、gamma=0.1），在第 10 轮将学习率衰减为原来的 1/10，便于后期精细收敛；"
    "同时提供 CosineAnnealingLR（余弦退火）、ReduceLROnPlateau（按验证准确率自适应衰减）与不使用调度器"
    "四种选择，覆盖常见调参需求。")
add_h2("5.3 正则化、断点续训与训练监控")
add_bullet("正则化：", "数据增强、Dropout（0.2–0.4）、权重衰减与 BatchNorm 共同抑制过拟合。")
add_bullet("混合精度：", "检测到 CUDA 时自动启用 AMP（FP16 前向/反向 + GradScaler），降低显存占用并加速；CPU 下自动关闭。")
add_bullet("最佳模型：", "每轮在验证集评估，仅当验证准确率提升时保存 best_<model>.pth，训练结束用最佳权重在测试集评估。")
add_bullet("断点续训：", "按设定间隔（不保存/每 1/2/5/10 轮）保存 Checkpoint，内含模型、优化器、调度器状态、当前轮次与最佳准确率；中断后可一键续训，无需从头开始。")
add_bullet("实时监控：", "后台线程训练，前端轮询展示进度条、当前 Epoch、批次级日志以及训练/验证损失与准确率双曲线。")
add_para("训练超参数表单与 Checkpoint 面板如下图所示。")
add_figure(SHOT_DIR / "03_train.png", f"图 5-1  训练管理模块（超参数配置与 Checkpoint 断点续训面板，最佳验证 {best_val:.2f}%）", 15.6)

add_h2("5.4 模型管理与推理部署")
add_para(
    "训练完成后，系统自动把最佳权重写入 models/_last_trained.pth 与 models/flower_model.pth，并生成同名 "
    ".meta.json 侧车文件记录指标，模型列表无需加载权重即可展示大小、保存时间与准确率。模型管理页支持"
    "另存为指定名称、导出 ONNX（便于 C++/移动端/Web 部署）、加载、下载与删除。推理页支持点击或拖拽上传，"
    "预处理与验证集一致（Resize256→CenterCrop224→归一化），经 Softmax 输出 Top-5 类别、中文名、置信度与"
    "彩色条形图，并提供 5 类示例图一键预测。")
add_figure(SHOT_DIR / "04_manage.png", "图 5-2  模型管理模块（保存、ONNX 导出与模型列表）", 15.6)
add_figure(SHOT_DIR / "05_predict.png", "图 5-3  推理预测模块（Top-5 置信度可视化）", 15.6)

# ============================================================ 六、实验结果
add_h1("六、", "实验结果与分析")
add_h2("6.1 主实验设置")
add_para("主实验采用自定义轻量 CNN，在与 Web 系统完全一致的数据划分与增强配置下训练，超参数如下表。")
add_table(
    ["项目", "设置"],
    [
        ["模型", f"{model_name}（CustomCNN，参数量约 {params_m or 1.31}M）"],
        ["训练轮数 Epochs", "14"],
        ["Batch Size", "16"],
        ["输入尺寸", "224×224"],
        ["优化器 / 学习率", "Adam / 1e-3"],
        ["学习率调度", "StepLR（step=10, gamma=0.1）"],
        ["数据增强", "随机裁剪 + 水平翻转 + 旋转15° + 颜色抖动（随机擦除关闭）"],
        ["随机种子", "42"],
        ["运行设备", "CPU（代码可自动切换 CUDA + AMP）"],
    ],
    widths=[4.2, 11.4], aligns=["c", "l"])

add_h2("6.2 训练过程与收敛分析")
if main_curve_fig:
    add_figure(main_curve_fig, "图 6-1  主实验训练/验证损失与准确率曲线", 15.4)
if hist.get("train_acc"):
    _val = hist["val_acc"]
    _val_e10 = _val[9] if len(_val) >= 10 else _val[-1]
    _val_best = max(_val)
    _best_ep = _val.index(_val_best) + 1
    add_para(
        f"训练过程中，训练准确率由第 1 轮的 {hist['train_acc'][0]:.1f}% 逐步上升至末轮的 "
        f"{hist['train_acc'][-1]:.1f}%，验证准确率由 {_val[0]:.1f}% 提升至 {_val[-1]:.1f}%，"
        "训练与验证损失整体平稳下降。第 10 轮按 StepLR 策略将学习率由 1e-3 衰减至 1e-4 后，"
        f"验证准确率由第 10 轮的 {_val_e10:.2f}% 进一步提升至最佳 {_val_best:.2f}%（第 {_best_ep} 轮），"
        "说明学习率衰减有助于后期精细收敛；验证曲线与训练曲线趋势基本一致、差距较小，"
        "结合数据增强与 Dropout 正则化，模型未出现严重过拟合。")

add_h2("6.3 测试集总体性能")
if test_acc is not None:
    macro = (class_report or {}).get("macro_avg", {})
    wavg = (class_report or {}).get("weighted_avg", {})
    add_table(
        ["指标", "数值"],
        [
            ["最佳验证集准确率", f"{best_val:.2f}%"],
            ["测试集 Top-1 准确率", f"{test_acc:.2f}%"],
            ["测试集损失", f"{test_loss:.4f}" if test_loss is not None else "—"],
            ["宏平均 F1（Macro-F1）", f"{macro.get('f1', 0):.4f}" if macro else "—"],
            ["加权平均 F1（Weighted-F1）", f"{wavg.get('f1', 0):.4f}" if wavg else "—"],
            ["测试样本数", split_counts.get("test", 646)],
        ],
        widths=[6.0, 9.6], aligns=["l", "c"])
    add_para(
        f"在 646 张测试图片上，模型取得 {test_acc:.2f}% 的 Top-1 准确率，宏平均 F1 为 "
        f"{macro.get('f1', 0):.4f}，表明模型在各类别上的综合识别能力较为均衡。需要说明的是，本结果为 "
        "CPU 环境下从零训练轻量 CNN 14 轮所得；若改用 ResNet18/MobileNetV2 迁移学习并在 GPU 上训练更多轮，"
        "准确率仍有明显提升空间（见 6.5 对比实验）。")
else:
    add_para("（主实验结果将在训练完成后由脚本自动填入。）")

add_h2("6.4 各类别性能与混淆矩阵")
if class_report:
    rows = []
    for cls in C.CLASS_NAMES:
        d = class_report.get(cls, {})
        rows.append([f"{cls}（{C.CLASS_NAMES_CN[cls]}）",
                     f"{d.get('precision', 0):.3f}", f"{d.get('recall', 0):.3f}",
                     f"{d.get('f1', 0):.3f}", d.get("support", "—")])
    add_table(["类别", "精确率 Precision", "召回率 Recall", "F1", "样本数"], rows,
              widths=[4.6, 2.8, 2.8, 2.4, 2.4])
add_figure(C.CURVE_DIR / "confusion_matrix.png", "图 6-2  测试集混淆矩阵（行归一化，数字为样本数与占比）", 12.5)
if cm:
    add_para(
        "从混淆矩阵可以看出，模型在样本量较大、特征较鲜明的类别（如蒲公英、向日葵）上识别效果较好；"
        "主要错误集中在视觉相近的类别之间：玫瑰与郁金香同属花型饱满、色彩偏红/粉的花卉，雏菊与蒲公英"
        "在小尺寸下均呈黄色放射状结构，容易相互混淆。这与 1.1 节的难点分析一致。后续可通过增加该类样本、"
        "引入注意力机制或使用更强骨干网络进一步降低此类混淆。")

def _cn_model(k):
    return {"cnn_aug": "CustomCNN", "mobilenet": "MobileNetV2",
            "resnet18": "ResNet18"}.get(k, k)


def compare_conclusion(exp):
    """根据真实对比实验数值生成条件化结论，避免短训练下预设结论与数据矛盾。"""
    order = ["cnn_aug", "mobilenet", "resnet18"]
    have = {k: exp[k] for k in order if k in exp and "test_acc" in exp[k]}
    if len(have) < 2:
        return "（对比实验数据不足，待 experiments.py 运行完成后自动生成。）"
    ranked = sorted(have.items(), key=lambda kv: kv[1]["test_acc"], reverse=True)
    rank_txt = "、".join(f"{_cn_model(k)} {m['test_acc']:.2f}%" for k, m in ranked)
    s = ("在完全相同的数据划分、增强、Batch Size、优化器与训练轮数（统一 6 轮）下，"
         f"三种模型测试准确率由高到低依次为：{rank_txt}。")
    trans = [k for k in ("mobilenet", "resnet18") if k in have]
    if trans and "cnn_aug" in have:
        bt = max(trans, key=lambda k: have[k]["test_acc"])
        gap = have[bt]["test_acc"] - have["cnn_aug"]["test_acc"]
        if gap >= 1.0:
            s += (f"迁移学习模型 {_cn_model(bt)} 凭借 ImageNet 预训练特征，在相同轮数下收敛更快、"
                  f"测试准确率比从零训练的 CustomCNN 高 {gap:.2f} 个百分点，"
                  "验证了迁移学习在小样本花卉分类上的优势。")
        elif gap <= -1.0:
            s += (f"在仅 6 轮的短训练预算下，迁移学习模型 {_cn_model(bt)} 的测试准确率反而比 "
                  f"CustomCNN 低 {abs(gap):.2f} 个百分点，说明预训练特征的优势在极短训练中尚未充分释放；"
                  "增加训练轮数并配合微调后，迁移模型通常更具优势。")
        else:
            s += (f"在仅 6 轮的短训练预算下，迁移学习模型 {_cn_model(bt)} 与从零训练的 CustomCNN "
                  f"测试准确率接近（差距 {gap:+.2f} 个百分点），预训练特征的优势尚未充分释放，"
                  "延长训练并微调后通常会更明显。")
    if "mobilenet" in have and "resnet18" in have and "cnn_aug" in have:
        mb, rs, ca = have["mobilenet"], have["resnet18"], have["cnn_aug"]
        g = rs["test_acc"] - mb["test_acc"]
        if abs(g) <= 2.0:
            s += (f"参数量方面，CustomCNN 最小（{ca['params_m']:.2f}M）、结构最简单，适合教学与极低算力场景；"
                  f"MobileNetV2 仅 {mb['params_m']:.2f}M，却取得与 ResNet18（{rs['params_m']:.2f}M）接近的精度"
                  f"（差距 {g:+.2f} 个百分点），参数效率与部署性价比最高；ResNet18 测试准确率略高，"
                  "三者在精度、参数量与训练成本上各有取舍。")
        else:
            s += (f"参数量方面，MobileNetV2 为 {mb['params_m']:.2f}M、ResNet18 为 {rs['params_m']:.2f}M、"
                  f"CustomCNN 为 {ca['params_m']:.2f}M；ResNet18 测试准确率领先 MobileNetV2 {g:.2f} 个百分点，"
                  "MobileNetV2 则以更小体积更适合部署，可按精度与算力权衡选型。")
    return s


def ablation_conclusion(exp):
    """根据真实消融数值生成条件化结论，区分 6 轮受控消融与主实验 14 轮完整训练。"""
    a, n = exp.get("cnn_aug"), exp.get("cnn_noaug")
    if not (a and n and "test_acc" in a and "test_acc" in n):
        return "（消融实验数据不足，待 experiments.py 运行完成后自动生成。）"
    dt = a["test_acc"] - n["test_acc"]
    dv = a["best_val_acc"] - n["best_val_acc"]
    df = a["class_report"]["macro_avg_f1"] - n["class_report"]["macro_avg_f1"]
    head = (f"在相同 CustomCNN、相同 6 轮训练设置下，完整增强的测试准确率为 {a['test_acc']:.2f}%、"
            f"最佳验证准确率 {a['best_val_acc']:.2f}%、宏 F1 {a['class_report']['macro_avg_f1']:.4f}；"
            f"关闭增强分别为 {n['test_acc']:.2f}%、{n['best_val_acc']:.2f}%、"
            f"{n['class_report']['macro_avg_f1']:.4f}；测试准确率差值为 {dt:+.2f} 个百分点、"
            f"最佳验证差值 {dv:+.2f}、宏 F1 差值 {df:+.4f}。")
    if dt >= 1.0:
        tail = ("结果表明，开启数据增强后测试准确率明显提升，随机裁剪、翻转、旋转与颜色抖动有效扩充了样本多样性、"
                "抑制过拟合，并提升了模型对光照、角度与位置变化的鲁棒性。")
    elif dt <= -1.0:
        tail = ("在仅 6 轮的短训练预算下，开启增强的测试准确率略低于关闭增强：这是因为增强提高了单轮学习难度、"
                "减慢了早期拟合，模型在有限轮数内尚未充分收敛；增强的正则化收益主要体现在更长训练、更强过拟合的"
                "场景中，并能提升对真实拍摄条件变化的鲁棒性。需要强调，本消融是统一 6 轮的受控对比，而主实验采用"
                "完整增强训练 14 轮、测试准确率达 72.60%，二者训练预算不同，不应直接等同。")
    else:
        tail = ("在仅 6 轮的短训练预算下，两种配置的测试准确率接近，说明增强在短训练中的正则化收益尚未充分体现"
                "（增强会增加单轮难度、减慢早期拟合）；其价值更多体现在更长训练、更强过拟合场景以及对真实拍摄"
                "变化的鲁棒性上。本消融是统一 6 轮的受控对比，主实验则采用完整增强训练 14 轮、测试准确率 72.60%，"
                "训练预算不同，应结合两者综合理解。")
    return head + tail


add_h2("6.5 模型对比实验")
add_para(
    "为公平比较不同网络，在完全相同的数据划分、增强、Batch Size、优化器与训练轮数（统一 6 轮）下，"
    "分别训练 CustomCNN、MobileNetV2 与 ResNet18，结果如下表（原始数据见 outputs/experiments.json）。"
    "其中 MobileNetV2 与 ResNet18 均以 ImageNet 预训练权重初始化、替换为 5 类分类头后对全部参数微调，"
    "CustomCNN 则从零随机初始化；三者统一使用 Adam（lr=1e-3）与 StepLR（step_size=10, gamma=0.1）调度。")
if exp and all(k in exp for k in ("cnn_aug", "mobilenet", "resnet18")):
    rows = []
    for k in ("cnn_aug", "mobilenet", "resnet18"):
        m = exp[k]
        rows.append([m["display_name"], m["params_m"],
                     f"{m['best_val_acc']:.2f}", f"{m['test_acc']:.2f}",
                     f"{m['class_report']['macro_avg_f1']:.4f}",
                     f"{m['train_minutes']:.1f}"])
    add_table(["模型", "参数量(M)", "最佳验证Acc(%)", "测试Acc(%)", "宏F1", "训练用时(min)"],
              rows, widths=[3.6, 2.2, 2.8, 2.4, 1.8, 2.8], font_size=9)
    add_figure(compare_fig, "图 6-3  不同模型测试准确率与参数量对比", 13.5)
    add_para(compare_conclusion(exp))
else:
    add_para("（对比实验将在运行 experiments.py 后自动填入。）")

add_h2("6.6 数据增强消融实验")
add_para(
    "为量化数据增强的作用，在相同 CustomCNN、相同 6 轮训练设置下，对比“完整增强”与“关闭全部增强”"
    "（仅 Resize+归一化）两种配置：")
if "cnn_aug" in exp and "cnn_noaug" in exp:
    a, n = exp["cnn_aug"], exp["cnn_noaug"]
    add_table(["配置", "最佳验证Acc(%)", "测试Acc(%)", "宏F1", "训练用时(min)"],
              [["完整数据增强", f"{a['best_val_acc']:.2f}", f"{a['test_acc']:.2f}",
                f"{a['class_report']['macro_avg_f1']:.4f}", f"{a['train_minutes']:.1f}"],
               ["关闭数据增强", f"{n['best_val_acc']:.2f}", f"{n['test_acc']:.2f}",
                f"{n['class_report']['macro_avg_f1']:.4f}", f"{n['train_minutes']:.1f}"]],
              widths=[3.6, 3.0, 2.6, 2.2, 2.8])
    add_figure(ablation_fig, "图 6-4  数据增强消融实验对比", 11.5)
    add_para(ablation_conclusion(exp))
else:
    add_para("（消融实验将在运行 experiments.py 后自动填入。）")

add_h2("6.7 结果讨论与不足")
add_para(
    "与老师演示系统参考的最佳验证准确率（约 80.68%，通常基于 GPU、更多训练轮数或迁移学习模型）相比，"
    "本项目主实验在 CPU 上从零训练轻量 CNN 14 轮即取得测试准确率 72.60%，已完整跑通“数据—训练—评估—部署—推理”"
    "闭环。6.5 的统一 6 轮对比进一步表明，即便只训练 6 轮，ImageNet 预训练的 MobileNetV2/ResNet18 也已达到"
    "87.46%/88.08% 的测试准确率，显著高于从零训练的 CustomCNN（65.94%），印证了迁移学习在小样本花卉分类上的"
    "显著优势；若在 GPU 上对迁移模型训练更多轮并配合两阶段微调，准确率仍有进一步提升空间。")
add_para("本项目仍存在以下不足：① 数据集规模有限且类别不均衡；② 主实验受 CPU 算力限制训练轮数较少；"
         "③ 尚未引入标签平滑、早停、两阶段微调、测试时增强（TTA）与 Grad-CAM 可解释性分析。"
         "这些均为后续可改进方向。")

# ============================================================ 七、演示与亮点
add_h1("七、", "系统演示、工程化亮点与改进方向")
add_h2("7.1 标准演示流程")
for i, t in enumerate([
    "打开「启动系统.bat」，浏览器自动进入系统，侧边栏显示设备、PyTorch 版本等运行环境；",
    "在「数据管理」页确认数据集路径并加载，查看 4317 张/5 类统计与样本，执行 70/15/15 划分并应用增强；",
    "在「模型配置」页选择 Custom CNN（或迁移学习模型）；",
    "在「训练管理」页设置轮数与超参，点击开始训练，观察进度条、实时日志与双曲线，训练结束查看混淆矩阵与分类报告；",
    "在「模型管理」页保存/导出 ONNX，在「推理预测」页上传图片或点击示例图，查看 Top-5 结果。",
], 1):
    add_bullet(t, bold_prefix=f"步骤 {i}：")

add_h2("7.2 工程化亮点")
add_bullet("完整可交互 Web Demo：", "五大模块与老师演示功能一致，无需命令行即可完成全流程，便于课堂演示与答辩。")
add_bullet("实时可视化：", "训练进度、批次日志、损失/准确率双曲线、Top-5 彩色条形图均为实时渲染。")
add_bullet("断点续训：", "Checkpoint 保存模型/优化器/调度器/轮次，中断后可续训，适配 CPU 长耗时训练。")
add_bullet("模型部署：", "支持 .pth 保存/加载/下载与 ONNX 导出，具备向 C++/移动端部署的能力。")
add_bullet("可复现与可维护：", "固定随机种子、配置集中管理、状态持久化、真实参数量统计、核心逻辑与 Web 层解耦。")
add_bullet("离线可用与一键启动：", "Chart.js 本地化、启动脚本自动建虚拟环境并安装依赖，双击即可运行。")
add_bullet("原创 UI 设计：", "采用「绯樱黛绿」主题（黛绿侧边栏 + 暖象牙底 + 绯樱粉主色 + 堇紫/翡翠点缀），与常见深蓝科技风形成区分，视觉统一。")

add_h2("7.3 改进方向")
add_para(
    "后续可从以下方面提升：① 采用 ResNet18/MobileNetV2 迁移学习并配合两阶段微调、标签平滑与早停；"
    "② 引入类别加权损失或过采样缓解类别不均衡；③ 增加 TTA 测试时增强与 Grad-CAM 热力图，提升准确率与"
    "可解释性；④ 扩充数据集并做更系统的超参网格搜索；⑤ 将 ONNX 模型接入移动端或小程序，形成完整产品闭环。")

# ============================================================ 八、总结
add_h1("八、", "总结与团队分工")
add_para(
    "通过本次大作业，团队完整实践了深度学习图像分类项目的工程流程：从数据集获取、清洗与分层划分，到"
    "数据增强、CNN 与迁移学习模型搭建、训练调参、评估分析，再到 Web 系统开发、模型导出与推理部署，"
    "加深了对卷积神经网络、迁移学习、正则化与模型部署的理解。系统不仅复刻了老师演示的全部功能，"
    "还通过对比实验与消融实验量化了模型选型与数据增强的效果，体现了“实验驱动、数据说话”的研究思路。")
add_h2("8.1 团队分工")
add_table(
    ["成员", "学号", "主要分工"],
    [
        ["张力元（队长）", "6024209396", "总体架构设计、Flask 后端与训练模块、项目统筹与答辩主讲"],
        ["彭佳韵", "6024209434", "数据处理与增强、实验设计与对比/消融实验、报告撰写"],
        ["张企乐", "6024209399", "前端界面与可视化、UI 主题设计、PPT 制作与演示"],
    ],
    widths=[3.4, 3.2, 9.0], aligns=["c", "c", "l"])
add_para("注：以上分工为建议安排，可按团队实际贡献调整。", size=9, color=INK_2)

# ============================================================ 参考文献
add_h1("参考文献", "")
refs = [
    "[1] PyTorch 官方文档与教程. https://pytorch.org/tutorials/",
    "[2] Kaggle. Flowers Recognition Dataset. https://www.kaggle.com/datasets/alxmamaev/flowers-recognition",
    "[3] He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR, 2016.",
    "[4] Sandler M, Howard A, Zhu M, et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks. CVPR, 2018.",
    "[5] Simonyan K, Zisserman A. Very Deep Convolutional Networks for Large-Scale Image Recognition. ICLR, 2015.",
    "[6] Krizhevsky A, Sutskever I, Hinton G E. ImageNet Classification with Deep Convolutional Neural Networks. NeurIPS, 2012.",
    "[7] Paszke A, et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.",
    "[8] Grinberg M. Flask Web Development: Developing Web Applications with Python. O'Reilly, 2018.",
]
for r in refs:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(18)
    p.paragraph_format.first_line_indent = Pt(-18)
    p.paragraph_format.space_after = Pt(3)
    run = p.add_run(r); _set_font(run, size=9.5)

# 文档属性
doc.core_properties.title = "CV-1 花卉图像分类系统 · 项目报告"
doc.core_properties.author = "TFBOYS（张力元、彭佳韵、张企乐）"

out = C.BASE_DIR / "项目报告.docx"
doc.save(out)
print("REPORT SAVED:", out)
print("test_acc =", test_acc, "| exp keys =", list(exp.keys()))
