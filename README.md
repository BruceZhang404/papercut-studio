# 剪纸工坊 · 交互式剪纸设计

图像处理大作业。把**照片**或**一句文字描述**变成可以真正剪出来的剪纸图案，然后在一块交互画布上修改图案细节、镂空和连接部分，最后导出 SVG / PNG / 作品卡。

![效果展示](train/results/showcase.png)

## 功能一览

| 环节 | 能做什么 |
| --- | --- |
| **输入** | 上传照片；输入文字描述生成图像；把"囍 / 福 / 新年快乐"直接做成文字剪纸；程序化生成团花、窗花、雪花 |
| **剪纸化** | 阳刻、阴刻、线刻、半调镂空、线描、套色分层 6 种风格，细节多少、圆润程度可调 |
| **镂空** | 锯齿纹、月牙纹、圆点、水滴、菱形、星形、柳叶、细缝、涡旋、水波、条纹、网格、冰裂 13 种传统纹样；另有"镂空笔"沿轨迹连续打孔 |
| **连接** | 体检（纸片数、镂空数、薄弱处）；自动搭桥把离散的纸连成一体；加固容易被撕断的细颈；"连接桥"工具手动搭桥 |
| **对称** | 对折、四折、旋转、团花；对称绘制（每一笔同时画在所有对称位置）；折痕线；展开动画 |
| **图层** | 多层套色，逐层改色、显隐、排序、合并 |
| **预览** | 纸张质感、窗花、走马灯（会转）、光影、装裱 5 种场景，多层视差 |
| **导出** | 矢量 SVG（带折痕线，可直接给刻字机 / 激光切割）、透明底 / 带投影 PNG、作品卡、工程文件 |

## 快速开始

```bash
./run.sh                 # 首次运行会自动创建虚拟环境并安装依赖
# 然后打开 http://127.0.0.1:8000
```

或者手动：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py --port 8000
```

**照片抠图**需要先下载分割网络权重（58 MB，不在 Git 仓库里）：

```bash
.venv/bin/python scripts/download_weights.py
```

只用文字剪纸、团花、雪花的话不需要任何下载。

**想用"文字描述 → 图像"**，先下载第三方模型（约 3.6 GB，放在 `data/models/`）：

```bash
.venv/bin/python scripts/download_models.py
# 国内网络访问 huggingface.co 慢的话：HF_ENDPOINT=https://hf-mirror.com .venv/bin/python scripts/download_models.py
```

模型加载后占好几 GB 内存，闲置 5 分钟会自动卸载。

## 仓库里没有的大文件

分割网络权重、数据集和第三方模型体积大，没有放进 Git 仓库（权重作为 GitHub Release 附件发布）。克隆后按需下载到下面这些位置：

| 内容 | 大小 | 放到哪里 | 获取方式 |
| --- | --- | --- | --- |
| 分割网络权重（自己训练的） | 58 MB | `papercut/models/weights/saliency_resunet.pt` | `.venv/bin/python scripts/download_weights.py` |
| DUTS-TR 训练集 | 约 270 MB | `data/DUTS/DUTS-TR/Image/`、`data/DUTS/DUTS-TR/Mask/` | `.venv/bin/python scripts/download_duts.py` |
| DUTS-TE 测试集 | 约 140 MB | `data/DUTS/DUTS-TE/Image/`、`data/DUTS/DUTS-TE/Mask/` | 同上；加 `--skip-test` 只下训练集 |
| SD-Turbo 文生图模型 | 约 2.6 GB | `data/models/sd-turbo/` | `.venv/bin/python scripts/download_models.py` |
| Qwen2.5-0.5B-Instruct 中译英模型 | 约 1 GB | `data/models/qwen2.5-0.5b-instruct/` | 同上 |

- **只用文字剪纸、团花、雪花**：不用下载任何东西。
- **想用照片抠图**：下载分割网络权重。权重来自本仓库的 GitHub Release；没有网络时也可以按"自己训练的模型"一节重新训练。
- **想用"文字描述 → 图像"**：下载分割网络权重和后两个模型。
- **想重新训练或评测分割网络**：下载数据集。
- **SD-Turbo / Qwen** 的下载脚本默认从 huggingface.co 拉取，国内网络慢的话在命令前加 `HF_ENDPOINT=https://hf-mirror.com`。

## 使用流程

界面右侧是 8 个步骤，左侧是画笔工具，顶部是撤销 / 重做和"对称绘制"开关。

1. **输入**：拖入照片，或写一句描述（如"一只展翅的蝴蝶"）点"生成图像"，或直接生成文字剪纸 / 团花。
2. **剪纸化**：换风格、调圆润度和细节，点"应用"。想换主体就回上一步重新上传。
3. **镂空**：选纹样、调间距和大小，可只作用于套索选区。开启"对称绘制"可以一圈一圈地刻。
4. **连接**：先看体检结果。纸片数大于 1 时点"自动连接"；红色标出的是细颈，可调"加固细颈"。
5. **对称**：选对称方式后点"把当前图层对称化"，或打开"对称绘制"边画边对称。
6. **图层**：套色模式下每层单独改色、调整叠放顺序。
7. **预览**：看看剪出来贴在窗户、灯笼上是什么效果。
8. **导出**：SVG 给切割设备，PNG 给文档，作品卡给汇报。

**工具快捷键**：`1`–`7` 切换工具，`[` `]` 调笔刷大小，`Ctrl/Cmd + Z` 撤销，`Ctrl/Cmd + Shift + Z` 重做，空格 + 拖动平移，滚轮缩放，`Esc` 取消选区。

## 手动实现的算法

| 模块 | 算法 | 代码 |
| --- | --- | --- |
| 显著性分割 | 手写 ResUNet（ResNet-18 风格残差编码器 + Attention U-Net 解码器 + 深监督），边界加权 BCE + Dice；推理时手写快速引导滤波贴合边缘 | `papercut/models/unet.py` `saliency.py` `train/` |
| 距离场平滑 | 有符号距离场 → 高斯平滑 → 阈值，磨圆轮廓尖角；细长结构用骨架膨胀保住 | `papercut/sdf.py` |
| 骨架 | Zhang–Suen 细化（向量化两遍迭代，粗形状先降采样再细化） | `papercut/sdf.py` |
| 线条 | 高斯模糊 + Canny 滞回阈值 + 细化，用于线刻和线描 | `papercut/stylize.py` |
| 半调镂空 | 旋转网格上按暗度决定孔径；孔径上限自适应收缩，保证纸不被切断 | `papercut/halftone.py` |
| 套色分层 | 手写 k-means（k-means++ 初始化 + Lloyd 迭代）对 Lab 颜色聚类 | `papercut/stylize.py` |
| 镂空纹样 | 13 种传统纹样，由距离场和骨架驱动摆放（Poisson-disk 采样、沿轮廓等距采样、沿骨架排布）；会切断纸张的纹样自动取消 | `papercut/motifs.py` |
| 连接修复 | 距离变换求每块纸的 Voronoi 划分，边界像素对作为候选桥，Kruskal 最小生成树取最短总桥长；沿骨架找细颈并加粗 | `papercut/connectivity.py` |
| 折叠对称 | 把基本域内的图案按对称群（镜像 / 旋转 / 二面体）展开 | `papercut/symmetry.py` |
| 团花 / 雪花 | 在极坐标里用周期偶函数描述每一圈纹样，天然对称；雪花用递归分叉 + 旋转复制 | `papercut/rosette.py` |
| 文字剪纸 | 字形渲染、缺字时自动换字体、"囍"用两个"喜"合成；阳刻 / 阴刻后自动搭桥 | `papercut/textcut.py` |
| 矢量化 | marching squares 亚像素轮廓追踪 → Douglas–Peucker 简化 → Schneider 三次贝塞尔拟合 | `papercut/vectorize.py` |

交互部分（`web/js/`）：图层合成与纸张质感、7 种画笔工具、对称绘制、5 种预览场景（窗花、走马灯、光影、装裱、纸张）、折叠展开动画、作品卡导出。

## 自己训练的模型：显著性分割网络

照片和文生图的结果都要先"抠出主体"才能做成剪纸，这一步用的是本项目自己训练的分割网络。

- **结构**：手写的 ResUNet。编码器是 ResNet-18 风格的残差块，解码器是带注意力门的上采样块，训练时加两个深监督头。ImageNet 预训练权重按参数名映射进手写的编码器（迁移学习），解码器从零训练。
- **数据**：[DUTS](http://saliencydetection.net/duts/)，DUTS-TR 10,553 张训练，DUTS-TE 5,019 张评测。
- **训练**：256×256 随机裁剪 + 翻转 + 颜色抖动，AdamW（解码器 lr 1e-3，编码器 0.3 倍）+ 预热余弦退火，batch 24，MPS 加速。

**结果**（DUTS-TE 全部 5,019 张，原分辨率，走应用里实际使用的推理流程）：

| | MAE ↓ | max F-measure ↑ | S-measure ↑ |
| --- | --- | --- | --- |
| 网络输出 | 0.0524 | 0.8732 | 0.8442 |
| + 引导滤波（应用默认） | 0.0538 | 0.8717 | 0.8450 |

训练 9 轮（先 5 轮 lr 1e-3，再从最佳权重续训 4 轮 lr 2.5e-4），MPS 上约 70 分钟；验证集最佳 MAE 0.0358。模型 14.5 M 参数，权重 58 MB。推理约 55 ms / 张（400×300）。

![训练曲线](train/results/train_curve.png)

![分割样例](train/results/saliency_samples.png)

**复现训练与评测**：

```bash
.venv/bin/python scripts/download_duts.py                       # 下载数据集到 data/DUTS/
.venv/bin/python train/train_saliency.py --epochs 12 --batch-size 24 --size 256
.venv/bin/python train/eval_saliency.py                         # 在 DUTS-TE 上评测
```

训练好的权重不随 Git 仓库分发，而是作为 [GitHub Release 附件](https://github.com/BruceZhang404/papercut-studio/releases) 发布，`scripts/download_weights.py` 会把它下载到 `papercut/models/weights/saliency_resunet.pt`。

## 第三方模型、数据与字体

| 资源 | 用途 | 许可 |
| --- | --- | --- |
| [stabilityai/sd-turbo](https://huggingface.co/stabilityai/sd-turbo) | 文字描述 → 图像（第三方预训练模型，本地推理） | [Stability AI Community License](https://huggingface.co/stabilityai/sd-turbo/blob/main/LICENSE.md)：研究 / 非商业可用 |
| [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | 把中文提示词译成英文（SD-Turbo 的文本编码器只懂英文） | Apache-2.0 |
| [DUTS](http://saliencydetection.net/duts/) | 显著性分割网络的训练与评测 | 学术使用 |
| Ma Shan Zheng、ZCOOL KuaiLe、Zhi Mang Xing 字体（`assets/fonts/`） | 文字剪纸 | SIL Open Font License 1.1 |
| torchvision ResNet-18 ImageNet 权重 | 分割网络编码器的初始化 | BSD-3-Clause |

## 目录结构

```
app.py                     FastAPI 服务入口
run.sh                     一键启动
papercut/
  api/routes.py            后端接口
  sdf.py connectivity.py   距离场 / 骨架；连通性分析与桥接修复
  motifs.py                镂空纹样
  vectorize.py             矢量化
  symmetry.py rosette.py   折叠对称；团花与雪花
  stylize.py halftone.py   照片风格化；半调镂空
  textcut.py               文字剪纸
  models/                  分割网络（权重用 scripts/download_weights.py 下载）
  text2img.py              文生图封装
train/                     训练、评测脚本与结果图
web/                       前端（原生 ES 模块 + Canvas，无构建步骤）
scripts/                   模型 / 数据集下载、效果展示图生成
tests/                     单元测试与接口测试
data/                      数据集与第三方模型（可删除，脚本可重新下载）
```

## 测试

```bash
.venv/bin/python -m pytest tests/ -q
```

## 已知限制

- 文生图依赖下载的第三方模型；中文提示词靠小模型翻译，个别词可能译得不准。
- SD-Turbo 没有安全过滤，不要把生成结果直接公开。
- 分割网络在自然照片上训练，主体不突出或背景杂乱的图片抠图效果一般，可以用剪刀笔 / 补纸笔手动修。
- 画布固定为 1024×1024；导出 SVG 时会先放大再追踪轮廓，曲线是平滑的。
- 预览里的模糊效果用了 Canvas 的 `filter`，在 Safari 上会退化，建议用 Chrome / Edge。
- 文生图在 Apple Silicon（MPS）或有 CUDA 的机器上每张约 2 秒；纯 CPU 上要几十秒。
