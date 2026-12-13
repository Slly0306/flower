# CV-1 花卉图像分类系统（Flower Classification System）

> 机器学习课程大作业 · 课题 CV-1：花卉图像分类系统
> 基于 **PyTorch + Flask + 原生前端（Chart.js）** 的全流程 Web 演示系统，覆盖
> **数据管理 → 模型配置 → 训练管理 → 模型管理 → 推理预测** 五大模块。

---

## 一、功能总览

| 模块 | 对应功能 |
| --- | --- |
| **数据管理** | 加载 Flowers Recognition 数据集；总图片数/类别数统计；5 类样本预览；70/15/15（可调）分层划分；水平翻转、随机裁剪、颜色抖动、随机擦除、旋转角度等数据增强配置 |
| **模型配置** | 4 种网络可选：Custom CNN（约 1.31M）、MobileNetV2（约 2.23M）、ResNet18（约 11.18M）、VGG16（约 134.28M），参数量由后端按真实模型统计 |
| **训练管理** | Epochs / 学习率 / Batch Size / 优化器（Adam·AdamW·SGD）/ 权重衰减 / 学习率调度器（StepLR·Cosine·Plateau）/ Checkpoint 存盘间隔；实时进度条、训练日志、损失曲线、准确率曲线；Checkpoint 断点续训与删除；训练结束自动测试集评估、混淆矩阵与分类报告 |
| **模型管理** | 保存当前模型为 `.pth`、导出 ONNX、模型列表（大小/时间/指标）、加载 / 下载 / 删除 |
| **推理预测** | 点击或拖拽上传图片（JPG/PNG/BMP/WEBP），输出 Top-5 类别、中文名、置信度与彩色条形图；内置 5 类示例图片一键预测 |

界面采用「**绯樱黛绿**」原创主题：黛绿侧边栏 + 暖象牙底色 + 绯樱粉主色 + 堇紫/翡翠点缀，
与常见的深蓝科技风演示版在视觉上明确区分。

---

## 二、目录结构

```
FlowerClassificationSystem/
├── app.py                     # Flask 后端：全部 HTTP API 与页面路由
├── requirements.txt           # Python 依赖
├── 启动系统.bat                # Windows 一键启动（自动建虚拟环境、装依赖、开浏览器）
├── README.md
├── data/
│   └── README.md              # 数据集下载与放置说明（数据集本身不入库）
├── core/                      # 后端核心包
│   ├── config.py              # 路径 / 类别 / 默认超参 / 配色
│   ├── models.py              # 4 种网络定义 + 模型工厂 + 参数量统计
│   ├── data_manager.py        # 数据集扫描、分层划分、增强、DataLoader
│   ├── trainer.py             # 后台训练线程、进度/日志/曲线、Checkpoint、评估
│   └── inferencer.py          # 模型加载与 Top-5 推理
├── templates/
│   └── index.html             # 单页应用骨架（五大模块视图）
├── static/
│   ├── css/style.css          # 「绯樱黛绿」主题样式
│   ├── js/app.js              # 前端交互、图表、轮询、上传预测
│   └── vendor/chart.umd.min.js# 本地 Chart.js（离线可用）
├── data/raw/flowers/          # 数据集（未入库，需按 data/README.md 下载；5 类共 4317 张）
│   ├── daisy/  dandelion/  rose/  sunflower/  tulip/
├── models/                    # 推理权重：flower_model.pth、_last_trained.pth（含 .meta.json）
├── outputs/
│   ├── experiments.json       # 对比/消融实验原始指标
│   ├── final_train_state.json# 主实验最终状态（指标/历史/分类报告/混淆矩阵）
│   ├── figures/               # 对比、消融、训练曲线、数据分布等图
│   ├── curves/                # 主实验混淆矩阵
│   ├── screenshots/          # 系统五大模块实拍截图
│   ├── experiments/<模型>/    # 四组对比/消融实验的曲线、混淆矩阵与指标
│   ├── checkpoints/           # 训练断点（不入库，可由训练重新生成）
│   └── uploads/               # 推理上传的临时图片（不入库）
└── ppt_build/                 # 汇报 PPT 的生成源码、XML 与素材（qa/ 为临时渲染图，不入库）
```

---

## 三、环境要求

- Windows 10/11（macOS / Linux 同样可运行，启动命令改为 `python app.py`）
- Python 3.10 ~ 3.13
- 内存 8GB 以上；**有 NVIDIA 显卡更佳**（本项目在 RTX 4060 Laptop 上验证，CPU 亦可运行）

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

如需 GPU 加速（NVIDIA 显卡），建议先安装 CUDA 版 PyTorch（以 CUDA 12.1 为例）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install flask numpy pillow matplotlib scikit-learn onnx
```

> 无显卡时使用 CPU 版 PyTorch 即可，Custom CNN 训练 14 轮约 50 分钟（CPU），
> 推理单张图片在 1 秒内完成。

### 2. 准备数据集

数据集为经典 **Flowers Recognition / flower_photos**（5 类，共 4317 张，约 228MB）。
**数据集未纳入 Git 仓库**（体积较大），请按 [`data/README.md`](data/README.md) 下载并放置：

- Kaggle 官方镜像（需免费 Kaggle 账号，结构标准）：<https://www.kaggle.com/datasets/alxmamaev/flowers-recognition>
- GitHub 免登录镜像（本项目实际使用，数据在仓库 `train/` 子目录）：<https://github.com/danannisar/flower_classification>
- TensorFlow 官方源（`flower_photos.tgz`）：<https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz>

放置为如下结构：

```
data/raw/flowers/
├── daisy/        # 764 张
├── dandelion/    # 1052 张
├── rose/         # 784 张
├── sunflower/    # 733 张
└── tulip/        # 984 张
```

也可以在「数据管理」页输入任意符合 `根目录/类别名/*.jpg` 结构的路径（如 `E:/flowers`）。

---

## 四、启动方式

### 方式 A：双击启动（推荐）

双击项目根目录下的 **`启动系统.bat`**，首次运行会自动创建虚拟环境并安装依赖，
随后自动打开浏览器访问 <http://127.0.0.1:5000>。关闭黑色命令行窗口即停止服务。

### 方式 B：命令行启动

```bash
cd FlowerClassificationSystem
python app.py
```

启动后浏览器访问 <http://127.0.0.1:5000>（若 5000 端口被占用会自动顺延到 5001/5050/8000，
具体地址以命令行窗口输出为准）。启动时会自动加载 `models/flower_model.pth`，无需重新训练即可体验推理。

---

## 五、标准使用流程（对应老师演示）

1. **数据管理**：确认数据集路径（默认已指向 `data/raw/flowers`）→ 点击「加载数据集」，
   查看 4317 张 / 5 类统计与样本预览 → 调整比例（默认 70/15/15）与 Batch Size →
   「执行划分」得到训练/验证/测试集数量 → 按需勾选数据增强并「应用增强配置」。
2. **模型配置**：选择网络（默认 Custom CNN）。
3. **训练管理**：设置 Epochs、学习率、优化器、调度器、Checkpoint 间隔 → 「开始训练」；
   实时查看进度条、日志与损失/准确率曲线；中断后可「断点续训」；训练结束自动生成
   测试集混淆矩阵与分类报告，并保存 `models/_last_trained.pth` 与 `models/flower_model.pth`。
4. **模型管理**：可把当前模型另存为指定名称、导出 ONNX、加载/下载/删除模型。
5. **推理预测**：上传图片或点击示例图片，查看 Top-5 预测结果与置信度。

---

## 六、关键实现说明

- **数据划分**：按类别分层抽样（固定随机种子 42，可复现），每类内部按比例切分，
  保证训练/验证/测试集类别分布一致；比例滑块联动保持总和 100%。
- **数据增强**：训练集使用 `RandomResizedCrop + RandomHorizontalFlip + RandomRotation +
  ColorJitter + 可选 RandomErasing`，验证/测试集使用确定性的 `Resize(256)+CenterCrop(224)`。
- **模型**：Custom CNN 为 4 个卷积阶段（64→128→256→384）+ BN + 全局平均池化 + 全连接；
  迁移学习模型自动替换分类头为 5 分类，预训练权重下载失败时优雅回退随机初始化。
- **训练**：后台线程执行，前端 1.2s 轮询状态；Checkpoint 保存模型/优化器/调度器/轮次/最佳准确率，
  支持完整断点续训；CUDA 可用时自动启用 AMP 混合精度。
- **推理**：Softmax 后取 Top-5，预处理与验证集一致；模型文件兼容网页版 checkpoint 字典与纯 state_dict。

---

## 七、常见问题

1. **端口被占用？** 程序会自动尝试 5000/5001/5050/8000，以窗口打印的地址为准。
2. **提示“请先执行数据划分”？** 进入「数据管理」页点击「执行划分」后再训练。
3. **GPU 未生效？** 侧边栏“设备”显示 CPU 时，说明安装的是 CPU 版 PyTorch；
   按第三节安装 CUDA 版即可，代码无需修改。
4. **ONNX 导出失败？** 确认已安装 `onnx`（`pip install onnx`）；不影响 `.pth` 训练与推理。
5. **数据集路径含中文/空格？** 支持，后端均使用绝对路径与安全校验。

---

## 八、配套交付物

- `项目报告.docx`：问题描述、方法设计、实验结果、分析总结（含真实训练曲线、混淆矩阵与对比/消融实验）。
- `汇报PPT.pptx`：10 分钟汇报 + 5 分钟答辩用幻灯片（每页含演讲备注）。
- `outputs/experiments.json`：对比实验与消融实验的原始指标，便于复现与核对。
- `models/flower_model.pth`：主实验训练好的推理权重，启动系统即可直接预测。

---

## 九、实验结果摘要

数据集按 **70% / 15% / 15%** 分层划分为 **3022 / 649 / 646**（seed=42）。

**主实验（Custom CNN，14 轮，lr=1e-3，Adam + StepLR）**：测试集 Top-1 准确率 **72.60%**，
最佳验证准确率 **74.88%**（第 13 轮），宏平均 F1 **0.7254**，测试损失 0.7014，参数量约 1.31M。

![主实验训练曲线](outputs/figures/main_curves.png)

![主实验混淆矩阵](outputs/curves/confusion_matrix.png)

**模型对比（统一 6 轮，公平比较）**：

| 模型 | 测试 Top-1 | 最佳验证 | 宏 F1 | 参数量 |
| --- | ---: | ---: | ---: | ---: |
| ResNet18（迁移学习） | **88.08%** | 90.91% | 0.8805 | 11.18M |
| MobileNetV2（迁移学习） | **87.46%** | 89.98% | 0.8765 | 2.23M |
| Custom CNN（从零训练） | 65.94% | 66.10% | 0.6598 | 1.31M |

![模型对比](outputs/figures/compare_models.png)

**消融实验（数据增强，Custom CNN，统一 6 轮）**：开启增强测试准确率 **65.94%**，
关闭增强 **61.46%**，增强带来 **+4.48pp** 提升，宏 F1 由 0.6114 提升至 0.6598。

![数据增强消融](outputs/figures/ablation.png)

> 完整指标、逐轮历史与四组实验的混淆矩阵见 `outputs/experiments.json` 与 `outputs/experiments/`。

---

## 十、团队与致谢

- 队伍：**TFBOYS** · 24 智能交互设计 1 班
- 成员：张力元（6024209396，队长）、彭佳韵（6024209434）、张企乐（6024209399）
- 课程：机器学习课程大作业 · 课题 CV-1「花卉图像分类系统」
- 数据集 Flowers Recognition / flower_photos 的版权归原作者所有，本仓库仅用于课程学习与交流。
