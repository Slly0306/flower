# 数据集目录（未纳入 Git）

本项目使用 5 类花卉图像数据集，共 **4317 张、约 228MB**，因体积较大未提交到 Git。
请下载后按下面结构放置到本目录（`data/raw/flowers/<类别名>/*.jpg`）：

```
data/raw/flowers/
├── daisy/        # 雏菊   764 张
├── dandelion/    # 蒲公英 1052 张
├── rose/         # 玫瑰   784 张
├── sunflower/    # 向日葵 733 张
└── tulip/        # 郁金香 984 张
```

## 下载来源（任选其一）

1. **Kaggle Flowers Recognition**（需免费 Kaggle 账号，目录结构标准）：
   <https://www.kaggle.com/datasets/alxmamaev/flowers-recognition>
2. **GitHub 镜像（免登录，本项目实际使用）**：
   <https://github.com/danannisar/flower_classification>
   数据集位于仓库的 `train/` 子目录（`train/daisy`、`train/dandelion`、`train/rose`、
   `train/sunflower`、`train/tulip`），下载后把这 5 个目录复制到 `data/raw/flowers/` 下即可。
3. **TensorFlow 官方 flower_photos**（`flower_photos.tgz`，解压后类别为复数目录名）：
   <https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz>

> 若解压出的目录名是 `roses` / `sunflowers` / `tulips` 等复数形式，重命名为
> `rose` / `sunflower` / `tulip` 即可；也可以在系统「数据管理」页直接选择任意符合
> `根目录/类别名/*.jpg` 结构的文件夹（例如 `E:/flowers`）。
