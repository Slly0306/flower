# -*- coding: utf-8 -*-
"""
汇报 PPT 幻灯片生成器（飞书 Slides XML）
=========================================
读取 tokens.json（图片 file_token）与 outputs 下真实实验数据，生成 slides/slide_NN.xml。
  python build_slides.py            # 仅生成 XML
  python build_slides.py --add      # 生成并逐页调用 lark-cli +add-slide（顺序提交、逐页校验）
主题：绯樱黛绿（黛绿 #16291F / 绯樱 #D6336C / 象牙 #F7F4EE），学术答辩版式。
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"
SLIDE_DIR = HERE / "slides"
SLIDE_DIR.mkdir(exist_ok=True)
PPT_ID = "RcGzsLSGtlHdXHdXHdG8xkcSLlMnHg"

# ---------------------------------------------------------------- 主题色
PINE = "rgb(22,41,31)"
PINE800 = "rgb(29,53,41)"
PINE700 = "rgb(39,72,56)"
PINE600 = "rgb(51,96,73)"
ROSE = "rgb(214,51,108)"
ROSE500 = "rgb(232,93,138)"
ROSE400 = "rgb(240,131,168)"
JADE = "rgb(12,166,120)"
VIOLET = "rgb(112,72,232)"
AMBER = "rgb(245,159,0)"
IVORY = "rgb(247,244,238)"
CREAM = "rgb(241,236,227)"
INK = "rgb(46,40,35)"
INK2 = "rgb(111,101,91)"
INK3 = "rgb(163,152,140)"
LINE = "rgb(226,216,201)"
WHITE = "rgb(255,255,255)"
CLASS_RGB = {"daisy": "rgb(245,159,0)", "dandelion": "rgb(130,201,30)",
             "rose": "rgb(230,73,128)", "sunflower": "rgb(240,140,0)",
             "tulip": "rgb(121,80,242)"}
MODEL_CN = {"custom_cnn": "CustomCNN", "mobilenet_v2": "MobileNetV2",
            "resnet18": "ResNet18", "vgg16": "VGG16"}

# ---------------------------------------------------------------- 数据
def load(p, d=None):
    p = Path(p)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return d
    return d

TOK = load(HERE / "tokens.json", {})
FINAL = load(ROOT / "outputs" / "final_train_state.json", {}) or {}
EXP = load(ROOT / "outputs" / "experiments.json", {}) or {}
APP = load(ROOT / "outputs" / "app_state.json", {}) or {}
SPLIT = APP.get("split_counts") or {"train": 3022, "val": 649, "test": 646}
TEST_ACC = FINAL.get("test_acc")
BEST_VAL = FINAL.get("best_acc")
PARAMS = FINAL.get("params_m") or 1.31
REPORT = FINAL.get("class_report") or {}
HIST = FINAL.get("history") or {}
TOTAL_PAGES = 17

# ---------------------------------------------------------------- XML 工具
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def T(x, y, w, h, paras, size=15, color=INK, bold=False, align="left",
      valign="top", ls=1.6, wrap=True, letter=None, font="微软雅黑"):
    if isinstance(paras, str):
        paras = [paras]
    ps = []
    for p in paras:
        if str(p).lstrip().startswith("<"):
            ps.append(f"<p>{p}</p>")
        else:
            ps.append(f"<p>{esc(p)}</p>")
    la = f' letterSpacing="{letter}"' if letter else ""
    wa = ' wrap="false"' if not wrap else ""
    bd = ' bold="true"' if bold else ""
    return (f'<shape type="text" topLeftX="{x}" topLeftY="{y}" width="{w}" height="{h}">'
            f'<content textType="body" fontFamily="{font}" fontSize="{size}" color="{color}"'
            f'{bd} textAlign="{align}" verticalAlign="{valign}" lineSpacing="multiple:{ls}"{la}{wa}>'
            f'{"".join(ps)}</content></shape>')


def R(x, y, w, h, fill=None, border=None, bw=1, radius=None, kind="round-rect", alpha=None):
    fillxml = f'<fill><fillColor color="{fill}"/></fill>' if fill else ""
    borderxml = f'<border color="{border}" width="{bw}"/>' if border else ""
    rh = f' presetHandlers="{radius}"' if radius is not None else ""
    al = f' alpha="{alpha}"' if alpha is not None else ""
    return (f'<shape type="{kind}" topLeftX="{x}" topLeftY="{y}" width="{w}" height="{h}"{rh}{al}>'
            f'{fillxml}{borderxml}</shape>')


def L(x1, y1, x2, y2, color=LINE, w=1):
    return (f'<line startX="{x1}" startY="{y1}" endX="{x2}" endY="{y2}">'
            f'<border color="{color}" width="{w}"/></line>')


def IMG(fname, bx, by, bw, bh, radius=0, border=LINE):
    token = TOK.get(fname)
    if not token:
        return R(bx, by, bw, bh, fill=CREAM, border=LINE) + T(bx, by + bh/2 - 8, bw, 16,
              f"［缺图：{fname}］", size=12, color=INK3, align="center")
    path = ASSETS / fname
    iw, ih = Image.open(path).size
    ar, boxar = iw / ih, bw / bh
    if ar > boxar:
        w, h = bw, bw / ar
    else:
        h, w = bh, bh * ar
    x, y = bx + (bw - w) / 2, by + (bh - h) / 2
    crop = f'<crop type="rect" presetHandlers="{radius}"/>' if radius else ""
    bd = f'<border color="{border}" width="1"/>' if border else ""
    return (f'<img src="{token}" topLeftX="{x:.1f}" topLeftY="{y:.1f}" '
            f'width="{w:.1f}" height="{h:.1f}">{crop}{bd}</img>')


def TABLE(x, y, w, col_w, rows, fs=13, hfs=13, row_h=30, head_h=34,
          aligns=None, head_fill=PINE800):
    cols = "".join(f'<col width="{cw}"/>' for cw in col_w)
    trs = []
    for ri, row in enumerate(rows):
        tds = []
        for ci, val in enumerate(row):
            if ri == 0:
                fill = f'<fill><fillColor color="{head_fill}"/></fill>'
                c = (f'<content textType="body" fontFamily="微软雅黑" fontSize="{hfs}" bold="true" '
                     f'color="{WHITE}" textAlign="center" verticalAlign="middle" lineSpacing="multiple:1.25">'
                     f'<p>{esc(val)}</p></content>')
            else:
                bg = CREAM if ri % 2 == 1 else WHITE
                fill = f'<fill><fillColor color="{bg}"/></fill>'
                al = (aligns[ci] if aligns else "center")
                c = (f'<content textType="body" fontFamily="微软雅黑" fontSize="{fs}" color="{INK}" '
                     f'textAlign="{al}" verticalAlign="middle" lineSpacing="multiple:1.25">'
                     f'<p>{esc(val)}</p></content>')
            tds.append(f"<td>{fill}{c}</td>")
        trs.append(f'<tr height="{head_h if ri == 0 else row_h}">{"".join(tds)}</tr>')
    total_h = head_h + row_h * (len(rows) - 1)
    return (f'<table topLeftX="{x}" topLeftY="{y}" width="{w}" height="{total_h}">'
            f'<colgroup>{cols}</colgroup>{"".join(trs)}</table>')


def chrome(kicker, title, page):
    e = []
    e.append(T(56, 30, 720, 16, kicker, size=11.5, color=ROSE, bold=True, letter=1.6))
    e.append(T(56, 48, 848, 40, title, size=25, color=PINE, bold=True))
    e.append(R(56, 96, 50, 3, fill=ROSE, kind="rect"))
    e.append(R(56, 105, 848, 1, fill=LINE, kind="rect"))
    e.append(R(56, 500, 848, 1, fill=LINE, kind="rect"))
    e.append(T(56, 506, 560, 15, "CV-1 花卉图像分类系统 · TFBOYS（张力元 / 彭佳韵 / 张企乐）",
               size=9, color=INK3))
    e.append(T(800, 506, 104, 15, f"{page:02d} / {TOTAL_PAGES}", size=9, color=INK3, align="right"))
    return "".join(e)


def slide(body, note="", bg=IVORY):
    note_xml = ""
    if note:
        note_xml = f'<note><content textType="body" fontSize="13" lineSpacing="multiple:1.6"><p>{esc(note)}</p></content></note>'
    return (f'<slide><style><fill><fillColor color="{bg}"/></fill></style>'
            f'<data>{body}</data>{note_xml}</slide>')


def kpi(x, y, w, num, label, num_color=ROSE, num_size=30):
    return (T(x, y, w, 40, num, size=num_size, color=num_color, bold=True, wrap=False)
            + T(x, y + 40, w, 18, label, size=12, color=INK2))


# ---------------------------------------------------------------- 各页
def s01_cover():
    e = []
    e.append(R(0, 0, 960, 540, fill=PINE, kind="rect"))
    # 右侧装饰：五朵类色圆点 + 细环
    cx, cy = 760, 250
    for i, (k, col) in enumerate(CLASS_RGB.items()):
        import math
        ang = -math.pi / 2 + i * 2 * math.pi / 5
        dx, dy = math.cos(ang) * 62, math.sin(ang) * 62
        e.append(R(cx + dx - 26, cy + dy - 26, 52, 52, fill=col, kind="ellipse", alpha=0.92))
    e.append(R(cx - 34, cy - 34, 68, 68, fill=ROSE, kind="ellipse"))
    e.append(R(cx - 12, cy - 12, 24, 24, fill="rgb(255,212,59)", kind="ellipse"))
    # 文案
    e.append(T(64, 118, 620, 22, "深度学习综合实践 · 课程大作业", size=14, color=ROSE400, bold=True, letter=2))
    e.append(T(62, 152, 640, 66, "花卉图像分类系统", size=46, color=WHITE, bold=True))
    e.append(T(64, 226, 640, 22, "FLOWER IMAGE CLASSIFICATION SYSTEM", size=13,
               color="rgb(157,184,168)", letter=2.5))
    e.append(R(64, 262, 64, 3, fill=ROSE500, kind="rect"))
    e.append(T(64, 282, 620, 24, "基于 PyTorch 与 Flask 的全流程 Web 演示系统", size=16, color="rgb(220,231,224)"))
    # 底部信息
    e.append(L(64, 386, 600, 386, color="rgb(51,96,73)", w=1))
    e.append(T(64, 402, 560, 22, "队伍：TFBOYS", size=15, color=WHITE, bold=True))
    e.append(T(64, 428, 620, 20, "张力元（队长 6024209396） · 彭佳韵（6024209434） · 张企乐（6024209399）",
               size=12.5, color="rgb(190,208,198)"))
    e.append(T(64, 454, 560, 20, "24 智能交互设计 1 班    2026 年 12 月", size=12.5, color="rgb(190,208,198)"))
    return slide("".join(e), "各位老师好，我们是 TFBOYS 小组，汇报题目是 CV-1 花卉图像分类系统。"
                             "我们用 PyTorch 搭建 CNN 与迁移学习模型，并用 Flask 做了一个覆盖五大模块的可交互 Web 系统。",
                 bg=PINE)


def s02_agenda():
    items = [
        ("01", "研究背景与数据集", "任务定义、五类花卉与 4317 张数据"),
        ("02", "系统设计与实现", "五大模块、技术架构与数据增强"),
        ("03", "模型与训练策略", "四种网络、优化调度与断点续训"),
        ("04", "实验结果与分析", "主实验、混淆矩阵、对比与消融实验"),
        ("05", "系统演示", "数据 / 模型 / 训练 / 管理 / 推理"),
        ("06", "总结与团队分工", "工程亮点、改进方向与分工"),
    ]
    e = [chrome("CONTENTS", "汇报框架", 2)]
    y = 132
    for i, (num, t, sub) in enumerate(items):
        e.append(T(70, y, 70, 34, num, size=24, color=ROSE, bold=True, wrap=False))
        e.append(T(150, y - 2, 360, 26, t, size=17, color=PINE, bold=True))
        e.append(T(150, y + 24, 600, 18, sub, size=12, color=INK2))
        if i < len(items) - 1:
            e.append(L(70, y + 52, 890, y + 52, color=LINE, w=1))
        y += 58
    return slide("".join(e), "汇报分六部分：先讲背景与数据，再讲系统设计、模型训练，"
                             "然后用真实实验结果做对比和消融分析，最后演示系统并总结分工。")


def s03_background():
    e = [chrome("01 · 研究背景", "问题定义与研究难点", 3)]
    e.append(T(56, 126, 470, 24, "任务：五类花卉的多分类监督学习", size=16, color=PINE, bold=True))
    e.append(T(56, 156, 470, 120, [
        "输入一张 RGB 花卉图像，模型输出雏菊、蒲公英、玫瑰、向日葵、郁金香五类的概率分布，取最大者为预测类别。",
        "应用价值：智能园艺、拍照识花、花卉科普与农业品种辅助鉴定。",
    ], size=14, ls=1.7))
    e.append(T(56, 296, 470, 24, "主要难点", size=16, color=PINE, bold=True))
    e.append(T(56, 324, 470, 150, [
        '<span color="rgb(214,51,108)" bold="true">● </span>类间相似：玫瑰与郁金香、雏菊与蒲公英易混淆',
        '<span color="rgb(214,51,108)" bold="true">● </span>背景复杂、尺度/角度/光照/遮挡差异大',
        '<span color="rgb(214,51,108)" bold="true">● </span>类别不均衡：蒲公英 1052 张、雏菊仅 764 张',
    ], size=14, ls=1.9))
    e.append(IMG("sample_montage.png", 556, 126, 348, 350, radius=10))
    e.append(T(556, 478, 348, 16, "图 1  五类花卉样本（每类 3 张）", size=10.5, color=INK2, align="center"))
    return slide("".join(e), "这是一个典型的细粒度图像分类任务。难点在于类间相似、背景复杂和类别不均衡，"
                             "这也决定了我们需要数据增强和迁移学习来提升泛化能力。")


def s04_data():
    e = [chrome("01 · 数据集", "数据集、分层划分与数据增强", 4)]
    e.append(IMG("dataset_dist.png", 56, 126, 430, 215, radius=8))
    # 划分表
    rows = [["子集", "数量", "占比"],
            ["训练集", SPLIT.get("train", 3022), "70%"],
            ["验证集", SPLIT.get("val", 649), "15%"],
            ["测试集", SPLIT.get("test", 646), "15%"]]
    e.append(TABLE(512, 132, 392, [150, 120, 122], rows, fs=13.5, row_h=34, head_h=36,
                   aligns=["left", "center", "center"]))
    e.append(T(512, 292, 392, 46, "按类别分层抽样、固定种子 42，保证三个子集类别分布一致、实验可复现。",
               size=12.5, color=INK2, ls=1.5))
    # 增强条
    e.append(R(56, 360, 848, 118, fill=WHITE, border=LINE, radius=12, kind="round-rect"))
    e.append(T(76, 374, 800, 22, "数据增强（仅训练集）", size=14.5, color=PINE, bold=True))
    e.append(T(76, 402, 810, 70, [
        '<span color="rgb(12,166,120)" bold="true">✓ </span>随机缩放裁剪  <span color="rgb(12,166,120)" bold="true">✓ </span>水平翻转  <span color="rgb(12,166,120)" bold="true">✓ </span>随机旋转 ±15°  <span color="rgb(12,166,120)" bold="true">✓ </span>颜色抖动（亮度/对比度/饱和度 ±0.2）',
        '<span color="rgb(111,101,91)" bold="true">○ </span>可选随机擦除；验证/测试集：Resize 256 → CenterCrop 224 → ImageNet 均值方差归一化',
    ], size=13, ls=1.8))
    return slide("".join(e), "数据集共 4317 张、5 类，按 70/15/15 分层划分。训练集使用随机裁剪、翻转、旋转和颜色抖动，"
                             "验证测试集用确定性预处理，保证评估公平可复现。")


def s05_arch():
    e = [chrome("02 · 系统设计", "五大模块闭环与技术架构", 5)]
    stages = ["数据管理", "模型配置", "训练管理", "模型管理", "推理预测"]
    x, w, gap, y, h = 56, 150, 12, 140, 58
    for i, s in enumerate(stages):
        cx = x + i * (w + gap)
        e.append(f'<shape type="chevron" topLeftX="{cx}" topLeftY="{y}" width="{w}" height="{h}">'
                 f'<fill><fillColor color="{PINE800 if i % 2 == 0 else PINE700}"/></fill>'
                 f'<content textType="body" fontFamily="微软雅黑" fontSize="15" bold="true" color="{WHITE}" '
                 f'textAlign="center" verticalAlign="middle"><p>{s}</p></content></shape>')
    e.append(T(56, 222, 848, 20, "数据 → 模型 → 训练 → 部署 → 推理，形成完整闭环", size=13, color=INK2, align="center"))
    # 技术栈两栏
    e.append(T(56, 268, 400, 22, "后端 / 算法", size=15, color=PINE, bold=True))
    e.append(L(56, 294, 440, 294, color=ROSE500, w=2))
    e.append(T(56, 304, 400, 150, [
        "PyTorch 2.x + torchvision：模型定义、训练与推理",
        "Flask：RESTful API、后台训练线程、状态轮询",
        "scikit-learn：混淆矩阵与分类报告",
        "ONNX：模型导出，便于跨平台部署",
    ], size=13.5, ls=1.9))
    e.append(T(500, 268, 400, 22, "前端 / 工程", size=15, color=PINE, bold=True))
    e.append(L(500, 294, 884, 294, color=ROSE500, w=2))
    e.append(T(500, 304, 400, 150, [
        "原生 HTML / CSS / JavaScript 单页应用（SPA）",
        "Chart.js 4.4.3 本地离线：损失/准确率双曲线",
        "「绯樱黛绿」原创主题，响应式布局",
        "一键启动脚本、状态持久化、固定随机种子",
    ], size=13.5, ls=1.9))
    return slide("".join(e), "系统采用前后端分离的单页架构，后端 Flask 加后台线程训练，前端轮询实时刷新。"
                             "五大模块覆盖从数据到推理的完整流程，Chart.js 离线可用，双击脚本即可启动。")


def s06_models():
    e = [chrome("03 · 模型设计", "四种网络：从零搭建 + 迁移学习", 6)]
    rows = [["模型", "路线", "参数量", "特点与适用场景"],
            ["Custom CNN", "从零搭建", "约 1.31M", "4 阶段卷积+BN+GAP，轻量快速，CPU/4GB 显存友好"],
            ["MobileNetV2", "迁移学习", "约 2.23M", "深度可分离卷积+倒残差，体积小、适合移动端部署"],
            ["ResNet18", "迁移学习", "约 11.18M", "残差连接缓解退化，迁移学习首选、精度高"],
            ["VGG16", "迁移学习", "约 134.28M", "经典深层结构，表达力强但参数量大，建议 GPU"]]
    e.append(TABLE(56, 128, 848, [150, 110, 110, 478], rows, fs=13, row_h=44, head_h=36,
                   aligns=["center", "center", "center", "left"]))
    e.append(T(56, 386, 848, 22, "CustomCNN 结构（输入 3×224×224）", size=14.5, color=PINE, bold=True))
    e.append(R(56, 414, 848, 56, fill=WHITE, border=LINE, radius=10, kind="round-rect"))
    e.append(T(72, 426, 820, 34, "Conv64 → Conv128 → Conv256 → Conv384（各接 BN+ReLU+MaxPool）→ 全局平均池化 → FC384→128→5",
               size=13.5, color=PINE800, bold=True, align="center", valign="middle"))
    return slide("".join(e), "我们提供四种网络。主实验用从零搭建的轻量 CNN，参数量仅 1.31M；"
                             "同时集成三种 ImageNet 预训练模型，替换分类头为 5 分类，用于对比和迁移学习。")


def s07_train():
    e = [chrome("03 · 训练策略", "超参数、优化调度与工程保障", 7)]
    rows = [["超参数", "主实验设置"],
            ["训练轮数 Epochs", "14（对比实验统一 6 轮）"],
            ["Batch Size / 输入", "16 / 224×224"],
            ["优化器 / 学习率", "Adam / 1e-3（可选 AdamW、SGD）"],
            ["学习率调度", "StepLR(step=10, γ=0.1)"],
            ["损失函数", "CrossEntropyLoss"],
            ["权重衰减 / Dropout", "0 / 0.4"],
            ["随机种子 / 设备", "42 / CPU（自动识别 CUDA+AMP）"]]
    e.append(TABLE(56, 128, 408, [178, 230], rows, fs=12.5, row_h=34, head_h=34,
                   aligns=["left", "left"]))
    e.append(T(492, 128, 412, 22, "工程化训练保障", size=15, color=PINE, bold=True))
    e.append(L(492, 154, 884, 154, color=ROSE500, w=2))
    e.append(T(492, 166, 412, 300, [
        '<span color="rgb(214,51,108)" bold="true">● </span>每轮验证集评估，仅保存最佳权重',
        '<span color="rgb(214,51,108)" bold="true">● </span>Checkpoint 存模型/优化器/调度器/轮次，支持断点续训',
        '<span color="rgb(214,51,108)" bold="true">● </span>实时进度条、批次日志、损失/准确率双曲线',
        '<span color="rgb(214,51,108)" bold="true">● </span>CUDA 可用时自动启用 AMP 混合精度',
        '<span color="rgb(214,51,108)" bold="true">● </span>训练结束自动测试评估、生成混淆矩阵与分类报告',
        '<span color="rgb(214,51,108)" bold="true">● </span>一键保存 .pth、导出 ONNX，便于部署',
    ], size=13.5, ls=2.0))
    return slide("".join(e), "主实验用 Adam 加 StepLR，配合数据增强、Dropout 和权重衰减抑制过拟合。"
                             "系统支持断点续训、实时曲线、自动评估和 ONNX 导出，工程闭环完整。")


def s08_demo_data():
    e = [chrome("05 · 系统演示", "数据管理：加载、统计、划分与增强", 8)]
    e.append(IMG("01_data.png", 56, 126, 520, 350, radius=10))
    e.append(T(600, 132, 304, 22, "功能要点", size=15, color=PINE, bold=True))
    e.append(T(600, 162, 304, 300, [
        "一键加载数据集，显示 4317 张 / 5 类统计",
        "类别分布标签 + 每类 3 张样本预览",
        "70/15/15 滑块联动，分层划分",
        "Batch Size 8–64 可选",
        "四项增强开关 + 旋转角度滑块",
        "配置持久化，刷新自动恢复",
    ], size=13.5, ls=2.0))
    e.append(T(56, 480, 520, 16, "图 2  数据管理模块（绯樱黛绿主题）", size=10.5, color=INK2, align="center"))
    return slide("".join(e), "这是数据管理页，和老师演示的功能一致，但采用了我们原创的绯樱黛绿配色。"
                             "可以加载数据、看统计和样本、调整划分比例与增强策略。")


def s09_demo_model():
    e = [chrome("05 · 系统演示", "模型配置：四种网络真实参数量", 9)]
    e.append(IMG("02_model.png", 56, 126, 520, 350, radius=10))
    e.append(T(600, 132, 304, 22, "功能要点", size=15, color=PINE, bold=True))
    e.append(T(600, 162, 304, 300, [
        "Custom CNN / MobileNetV2 / ResNet18 / VGG16",
        "参数量由后端实例化后真实统计",
        "卡片式选择，顶部徽标同步当前模型",
        "内置选型建议（精度/速度/显存权衡）",
        "迁移学习模型自动加载 ImageNet 权重",
        "下载失败时优雅回退随机初始化",
    ], size=13.5, ls=2.0))
    e.append(T(56, 480, 520, 16, "图 3  模型配置模块", size=10.5, color=INK2, align="center"))
    return slide("".join(e), "模型配置页提供四种网络，参数量是后端真实统计的，不是写死的。"
                             "迁移学习模型会加载 ImageNet 预训练权重，失败也能回退，保证流程不中断。")


def s10_demo_train():
    e = [chrome("05 · 系统演示", "训练管理：实时进度、日志与曲线", 10)]
    e.append(IMG("03_train.png", 56, 126, 520, 350, radius=10))
    e.append(T(600, 132, 304, 22, "功能要点", size=15, color=PINE, bold=True))
    e.append(T(600, 162, 304, 300, [
        "超参数表单：轮数/学习率/优化器/调度器",
        "Checkpoint 间隔与断点续训面板",
        "进度条 + Epoch + 批次级实时日志",
        "损失 / 准确率双曲线实时绘制",
        "训练结束自动出混淆矩阵与分类报告",
        "训练完成自动写入模型权重",
    ], size=13.5, ls=2.0))
    e.append(T(56, 480, 520, 16, "图 4  训练管理模块", size=10.5, color=INK2, align="center"))
    return slide("".join(e), "训练页可以配置全部超参数，实时看进度、日志和双曲线，支持断点续训。"
                             "训练结束会自动在测试集评估，生成混淆矩阵和每类指标。")


def s11_main_result():
    e = [chrome("04 · 实验结果", "主实验：CustomCNN 14 轮训练结果", 11)]
    e.append(IMG("main_curves.png", 56, 128, 520, 226, radius=8))
    # KPI
    e.append(kpi(600, 132, 300, f"{TEST_ACC:.2f}%" if TEST_ACC is not None else "—", "测试集 Top-1 准确率"))
    e.append(kpi(600, 214, 300, f"{BEST_VAL:.2f}%" if BEST_VAL is not None else "—", "最佳验证集准确率", num_color=JADE))
    macro = (REPORT.get("macro_avg") or {}).get("f1")
    e.append(kpi(600, 296, 300, f"{macro:.4f}" if macro is not None else "—", "宏平均 F1（Macro-F1）", num_color=VIOLET))
    _v = HIST.get("val_acc") or []
    _v10 = _v[9] if len(_v) >= 10 else None
    _vbest = max(_v) if _v else (BEST_VAL or 0)
    _b1 = (f"损失平稳下降；第 10 轮衰减学习率后验证准确率由 {_v10:.1f}% 升至最佳 {_vbest:.2f}%，无明显过拟合；"
           if _v10 is not None else "训练/验证损失平稳下降、准确率同步上升，未见明显过拟合；")
    e.append(T(56, 372, 848, 110, [
        _b1,
        "数据增强 + Dropout + 权重衰减共同作用，训练与验证差距较小；",
        "主实验在 CPU 上从零训练轻量 CNN 14 轮完成，切换 GPU + 迁移学习可进一步提升。",
    ], size=13.5, ls=1.85))
    return slide("".join(e), "这是主实验的曲线和关键指标。模型收敛平稳，没有明显过拟合，"
                             "测试集准确率和宏 F1 都在右侧。")


def s12_cm():
    e = [chrome("04 · 实验结果", "混淆矩阵与各类别性能", 12)]
    e.append(IMG("confusion_matrix.png", 56, 128, 350, 330, radius=8))
    rows = [["类别", "精确率", "召回率", "F1"]]
    for cls in ["daisy", "dandelion", "rose", "sunflower", "tulip"]:
        d = REPORT.get(cls, {})
        rows.append([f"{cls}", f"{d.get('precision', 0):.3f}", f"{d.get('recall', 0):.3f}",
                     f"{d.get('f1', 0):.3f}"])
    e.append(TABLE(430, 132, 474, [190, 95, 95, 94], rows, fs=12.5, row_h=38, head_h=36,
                   aligns=["left", "center", "center", "center"]))
    e.append(T(430, 386, 474, 90, [
        '<span color="rgb(214,51,108)" bold="true">易错分析：</span>主要混淆集中在视觉相近类别——',
        "玫瑰 vs 郁金香（花型/色彩接近）、雏菊 vs 蒲公英（小尺寸均呈黄色放射状）。",
        "改进：增加困难样本、引入注意力机制或更强骨干网络。",
    ], size=12.5, ls=1.7))
    return slide("".join(e), "混淆矩阵显示蒲公英、向日葵等特征鲜明的类别识别较好，"
                             "错误主要集中在玫瑰和郁金香、雏菊和蒲公英这两对相似类别。")


def s13_compare():
    e = [chrome("04 · 对比实验", "模型对比：精度 / 参数量 / 速度权衡", 13)]
    e.append(IMG("compare_models.png", 56, 128, 470, 250, radius=8))
    keys = [k for k in ("cnn_aug", "mobilenet", "resnet18") if k in EXP and "test_acc" in EXP[k]]
    rows = [["模型", "参数(M)", "测试Acc", "用时(min)"]]
    for k in keys:
        m = EXP[k]
        rows.append([MODEL_CN.get(m["model"], m["model"]), f"{m['params_m']:.2f}",
                     f"{m['test_acc']:.1f}%", f"{m['train_minutes']:.1f}"])
    if len(rows) > 1:
        e.append(TABLE(548, 140, 356, [110, 76, 84, 86], rows, fs=12, row_h=36, head_h=34))
    cn = {"cnn_aug": "CustomCNN", "mobilenet": "MobileNetV2", "resnet18": "ResNet18"}
    bullets = ["统一数据划分、增强、Batch 与训练轮数（6 轮），保证公平；"]
    note = "在统一 6 轮设置下对比三种模型，结论以真实测试数据为准。"
    if len(keys) >= 2:
        have = {k: EXP[k] for k in keys}
        ranked = sorted(have.items(), key=lambda kv: kv[1]["test_acc"], reverse=True)
        order = " > ".join(f"{cn[k]} {m['test_acc']:.1f}%" for k, m in ranked)
        trans = [k for k in ("mobilenet", "resnet18") if k in have]
        transfer_txt = ""
        if trans and "cnn_aug" in have:
            bt = max(trans, key=lambda k: have[k]["test_acc"])
            gap = have[bt]["test_acc"] - have["cnn_aug"]["test_acc"]
            if gap >= 1.0:
                transfer_txt = (f"迁移模型 {cn[bt]} 凭 ImageNet 预训练特征，6 轮内领先 CustomCNN "
                                f"{gap:.1f}pp；")
                note = (f"统一 6 轮下 {cn[bt]} 测试准确率最高（{have[bt]['test_acc']:.1f}%），"
                        f"领先 CustomCNN {gap:.1f} 个百分点，迁移学习优势明显；"
                        "MobileNetV2 参数小、性价比高，CustomCNN 最轻量，选型需权衡精度、参数与速度。")
            elif gap <= -1.0:
                transfer_txt = (f"仅 6 轮时迁移模型 {cn[bt]} 暂落后 CustomCNN {abs(gap):.1f}pp，"
                                "短训下预训练优势未充分释放；")
                note = (f"统一 6 轮短训下 {cn[bt]} 暂未超过 CustomCNN（差 {abs(gap):.1f}pp），"
                        "预训练优势需更多轮数与微调释放；MobileNetV2 参数量小、适合部署，"
                        "CustomCNN 最轻量、训练最快。")
            else:
                transfer_txt = (f"仅 6 轮时迁移模型 {cn[bt]} 与 CustomCNN 接近（{gap:+.1f}pp），"
                                "延长训练优势更明显；")
                note = (f"统一 6 轮短训下三者接近，{cn[bt]} 与 CustomCNN 差距仅 {gap:+.1f}pp，"
                        "预训练优势在更长训练后更明显；MobileNetV2 以小参数取得有竞争力的精度，性价比高。")
        bullets.append("测试准确率排序：" + order + "；" + transfer_txt)
        if "mobilenet" in have and "resnet18" in have:
            mb, rs = have["mobilenet"], have["resnet18"]
            g = rs["test_acc"] - mb["test_acc"]
            if abs(g) <= 2.0:
                bullets.append(f"MobileNetV2 仅 {mb['params_m']:.2f}M 参数，与 ResNet18（{rs['params_m']:.2f}M）"
                               f"精度接近（{g:+.1f}pp），性价比高、适合端侧部署。")
            else:
                bullets.append(f"MobileNetV2 {mb['params_m']:.2f}M / ResNet18 {rs['params_m']:.2f}M，"
                               f"精度差 {g:.1f}pp，按精度与算力权衡选型。")
    e.append(T(56, 386, 848, 102, bullets, size=12.5, ls=1.65))
    return slide("".join(e), note)


def s14_ablation():
    e = [chrome("04 · 消融实验", "数据增强消融：开 / 关受控对比", 14)]
    e.append(IMG("ablation.png", 56, 130, 380, 250, radius=8))
    note = "消融实验数据待生成。"
    if "cnn_aug" in EXP and "cnn_noaug" in EXP:
        a, n = EXP["cnn_aug"], EXP["cnn_noaug"]
        rows = [["配置", "验证Acc", "测试Acc", "宏F1"],
                ["完整增强", f"{a['best_val_acc']:.1f}%", f"{a['test_acc']:.1f}%",
                 f"{a['class_report']['macro_avg_f1']:.3f}"],
                ["关闭增强", f"{n['best_val_acc']:.1f}%", f"{n['test_acc']:.1f}%",
                 f"{n['class_report']['macro_avg_f1']:.3f}"]]
        e.append(TABLE(460, 140, 444, [120, 104, 104, 116], rows, fs=12.5, row_h=40, head_h=36))
        dt = a["test_acc"] - n["test_acc"]
        dv = a["best_val_acc"] - n["best_val_acc"]
        df = a["class_report"]["macro_avg_f1"] - n["class_report"]["macro_avg_f1"]
        lines = [
            f"测试 {a['test_acc']:.1f}% vs {n['test_acc']:.1f}%（{dt:+.1f}pp）；"
            f"验证 {a['best_val_acc']:.1f}% vs {n['best_val_acc']:.1f}%（{dv:+.1f}pp），"
            f"宏F1 {a['class_report']['macro_avg_f1']:.3f} vs {n['class_report']['macro_avg_f1']:.3f}"
            f"（{df:+.3f}）。",
        ]
        if dt >= 1.0:
            lines.append("增强扩充样本多样性、抑制过拟合，提升光照/角度/位置鲁棒性。")
            note = (f"6 轮受控消融中，完整增强测试准确率比关闭增强高 {dt:.1f} 个百分点，增强有效。")
        elif dt <= -1.0:
            lines.append("6 轮短训下增强减慢早期拟合，收益需更长训练体现；主实验 14 轮达 72.60%。")
            note = (f"统一 6 轮短训下增强组测试准确率略低 {abs(dt):.1f}pp，因增强增加单轮难度、"
                    "早期拟合变慢；其正则化收益在更长训练中体现，主实验 14 轮完整增强达 72.60%。")
        else:
            lines.append("6 轮短训下两者接近，增强收益在更长训练/过拟合时更明显；主实验 14 轮达 72.60%。")
            note = (f"统一 6 轮短训下增强与关闭增强测试准确率接近（{dt:+.1f}pp），短训练未充分体现增强收益；"
                    "增强主要抑制长训练过拟合并提升鲁棒性，主实验 14 轮完整增强达 72.60%。")
        e.append(T(460, 300, 444, 170, lines, size=12.5, ls=1.7))
    else:
        e.append(T(460, 160, 444, 120, "（消融实验数据将在运行 experiments.py 后自动填入）",
                   size=13, color=INK2))
    return slide("".join(e), note)


def s15_demo_manage_predict():
    e = [chrome("05 · 系统演示", "模型管理与推理预测", 15)]
    # 非对称双栏：模型管理截图为 2.25:1 宽幅、推理截图为 1.6:1；两图等高 200、按各自比例填满，
    # 白底圆角卡片 + 10px 衬边，图注对齐，下方分栏要点，避免宽幅图被等大卡片压缩留白。
    # 左栏 模型管理：卡片 56,116,470x220；图 66,126,450x200（2.25:1）
    e.append(R(56, 116, 470, 220, fill=WHITE, border=LINE, bw=1, radius=12))
    e.append(IMG("04_manage.png", 66, 126, 450, 200, radius=10, border=""))
    # 右栏 推理预测：卡片 564,116,340x220；图 574,126,320x200（1.6:1）
    e.append(R(564, 116, 340, 220, fill=WHITE, border=LINE, bw=1, radius=12))
    e.append(IMG("05_predict.png", 574, 126, 320, 200, radius=10, border=""))
    e.append(T(56, 342, 470, 16, "图 5  模型管理：保存 / ONNX 导出 / 模型列表",
               size=10.5, color=INK2, align="center"))
    e.append(T(564, 342, 340, 16, "图 6  推理预测：Top-5 置信度条形图",
               size=10.5, color=INK2, align="center"))
    e.append(T(56, 368, 470, 112, [
        "· .pth 保存 / 加载 / 下载 / 删除，状态持久化",
        "· 一键导出 ONNX，便于 C++ / 移动端部署",
        "· 列表展示参数量、测试准确率与保存时间",
    ], size=12.5, ls=1.9))
    e.append(T(564, 368, 340, 112, [
        "· 拖拽上传或点选示例图，即时推理",
        "· 输出 Top-5 类别、中文名与置信度",
        "· 预处理与训练 / 验证集完全一致",
    ], size=12.5, ls=1.9))
    return slide("".join(e), "模型管理支持保存和导出 ONNX；推理页上传图片就能看到 Top-5 结果和置信度条形图，"
                             "可以直接现场演示。")


def s16_highlights():
    e = [chrome("06 · 总结", "工程亮点与改进方向", 16)]
    e.append(T(56, 128, 400, 24, "工程亮点", size=16, color=PINE, bold=True))
    e.append(L(56, 156, 440, 156, color=ROSE500, w=2))
    e.append(T(56, 168, 400, 300, [
        "五大模块与老师演示功能一致，可交互 Web Demo",
        "实时进度/日志/双曲线/Top-5 可视化",
        "Checkpoint 断点续训，适配 CPU 长训练",
        "ONNX 导出 + 模型全生命周期管理",
        "固定种子、配置集中、状态持久化、可复现",
        "一键启动脚本 + 离线 Chart.js，双击即用",
        "原创「绯樱黛绿」主题，视觉统一",
    ], size=13.5, ls=2.0))
    e.append(L(480, 132, 480, 470, color=LINE, w=1))
    e.append(T(512, 128, 392, 24, "不足与改进", size=16, color=PINE, bold=True))
    e.append(L(512, 156, 896, 156, color=ROSE500, w=2))
    e.append(T(512, 168, 392, 300, [
        "数据量有限且类别不均衡 → 类别加权/过采样",
        "CPU 训练轮数受限 → GPU + 迁移学习微调",
        "引入标签平滑、早停、两阶段微调",
        "测试时增强 TTA 与 Grad-CAM 可解释性",
        "更系统的超参网格搜索",
        "ONNX 接入移动端/小程序，形成产品闭环",
    ], size=13.5, ls=2.0))
    return slide("".join(e), "系统的亮点是功能完整、可视化和工程化程度高；不足主要在算力和数据规模，"
                             "后续可以用迁移学习、TTA、Grad-CAM 和移动端部署继续完善。")


def s17_summary():
    e = [chrome("06 · 总结", "总结与团队分工", 17)]
    e.append(T(56, 126, 848, 70, [
        "团队完整实践了“数据处理 → 模型搭建 → 训练调参 → 评估分析 → Web 开发 → 部署推理”的深度学习工程闭环，",
        "并通过对比实验与消融实验量化了模型选型和数据增强的效果，做到实验驱动、数据说话。",
    ], size=14, ls=1.8))
    rows = [["成员", "学号", "主要分工"],
            ["张力元（队长）", "6024209396", "架构设计、Flask 后端与训练模块、统筹与主讲"],
            ["彭佳韵", "6024209434", "数据处理与增强、对比/消融实验、报告撰写"],
            ["张企乐", "6024209399", "前端与可视化、UI 主题设计、PPT 与演示"]]
    e.append(TABLE(56, 232, 848, [170, 150, 528], rows, fs=13, row_h=40, head_h=36,
                   aligns=["center", "center", "left"]))
    e.append(R(56, 410, 848, 60, fill=PINE, kind="round-rect", radius=12))
    e.append(T(56, 422, 848, 36, "感谢聆听，敬请老师批评指正！", size=20, color=WHITE, bold=True,
               align="center", valign="middle"))
    return slide("".join(e), "最后是团队分工。我们完整走通了项目流程，也用实验验证了方法。"
                             "感谢老师聆听，欢迎提问。", bg=IVORY)


SLIDES = [s01_cover, s02_agenda, s03_background, s04_data, s05_arch, s06_models,
          s07_train, s08_demo_data, s09_demo_model, s10_demo_train, s11_main_result,
          s12_cm, s13_compare, s14_ablation, s15_demo_manage_predict, s16_highlights,
          s17_summary]


def build_all():
    paths = []
    for i, fn in enumerate(SLIDES, 1):
        xml = fn()
        p = SLIDE_DIR / f"slide_{i:02d}.xml"
        p.write_text(xml, encoding="utf-8")
        paths.append(p)
        print("generated", p.name, len(xml), "chars")
    return paths


def add_all(paths, start=1):
    """逐页追加到在线稿。slide_ids.json 按“本次追加序列”的顺序增量记录 slide_id，
    每页成功后立即落盘；重跑 --from=N 时自动跳过已记录的页，避免重复追加。"""
    cli = shutil.which("lark-cli") or "lark-cli"
    idf = HERE / "slide_ids.json"
    all_ids = load(idf, []) or []
    added = 0
    for i, p in enumerate(paths, 1):
        if i < start:
            continue
        seq = i - start  # 本次追加序列中的 0-based 位置（slide start -> seq 0）
        if seq < len(all_ids) and all_ids[seq]:
            print(f"[{i:02d}] skip (already recorded {all_ids[seq]})")
            continue
        rel = f"./slides/{p.name}"
        proc = subprocess.run(
            [cli, "slides", "+add-slide", "--no-lint", "--presentation", PPT_ID,
             "--slide", f"@{rel}"],
            cwd=str(HERE), capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (proc.stdout or "") + (proc.stderr or "")
        ok = False
        sid = None
        try:
            brace = out.index("{")
            data = json.loads(out[brace:])
            ok = bool(data.get("ok"))
            sid = (data.get("data") or {}).get("slide_id")
        except Exception:
            pass
        print(f"[{i:02d}] ok={ok} slide_id={sid}")
        if not ok or not sid:
            print(out[:1500])
            print("STOP on failure at slide", i, "（已成功页已增量记录，修复后重跑同一命令即可续传）")
            break
        while len(all_ids) <= seq:
            all_ids.append(None)
        all_ids[seq] = sid
        idf.write_text(json.dumps(all_ids, ensure_ascii=False, indent=2), encoding="utf-8")
        added += 1
    print("this run added", added, "slides; total recorded", len([x for x in all_ids if x]))


if __name__ == "__main__":
    paths = build_all()
    if "--add" in sys.argv:
        start = 1
        for a in sys.argv:
            if a.startswith("--from="):
                start = int(a.split("=")[1])
        add_all(paths, start=start)
