# 纸上生花 · 交互式剪纸设计

> 图像处理大作业 · 纸上生花（JianChun AI 2.0 整合版）
> 把一句话或一张照片变成可以真正剪出来的中国剪纸，再在画布上精修、成形、装框与导出。

![纸上生花展示片封面](video/封面.jpg)

## 功能概览

| 模块 | 能做什么 |
| --- | --- |
| **文生剪纸（默认）** | 自由描述生成富场景剪纸；一次 1/2/4 个种子对比选优；支持传统民俗 / 北方剪纸 / 现代极简三种风格。生成后可做「保语义折剪」：中央主景保留，外圈按 6/8/10/12 折或自动折数折成对称星形边饰，可加莲瓣连珠圆框 / 回纹角花方窗框 / 左右镜像 / 去掉外轮廓。 |
| **原生团花（可选模式）** | 在「AI 自由创作 → 创作方式」中切换「原生团花 · 模型手绘花边」（默认关闭）。六段式结构化提示词让模型直接画出缠枝花卉外圈、分隔环与中央开光；内置 16 个主题（已验证/待验证标注）、外圈 4 种、对称方式 5 种、提示词预览、5000 字上限。生成后给出估算检测：圆形径向白环、方形专门方框分离度、近似对称、连通片、灰底/投影提示；多方案给「★估算推荐」。界面明确标注“倾向/近似/估算，不识别元素数量；复杂叙事请用默认模式”。 |
| **AI 图生剪纸 · 深度学习** | 上传人物 / 动物 / 风景照片，由 Z-Image-Turbo 图生图重绘，再做主体分割（可选）、颜色感知二值化、纹样概括、自动补桥、线宽修复，输出 1024 剪纸质成品；可载入画布继续编辑或导出 PNG/SVG。 |
| **写实图生剪纸 · FLUX.2 klein 4B** | 上传参考照片，由 FLUX.2 klein 4B 进行写实红纸重绘：保留原照姿态、光影与纸纹，重绘强度 30%–100%（默认 100%）可调，自动把纸面色调校准到编辑器默认朱红 `#c9271c`；可导出 PNG 或载入画布继续精修。 |
| **交互式剪纸编辑画布** | 初始空白画布。支持照片导入/阈值、魔棒与框选、12 种纹样替换（梅花、鱼鳞、柳叶、菱花等）、拉形、局部移动/旋转/缩放、纸色切换、多图层复制/隐藏/合并、撤销重做、自动自然桥接与手工连接笔、整幅简单取反的阴阳刻、方形/圆形传统成形、四种布景预览（宣纸/木框/暖光窗格/深色展板）、PNG/SVG/.jc 工程导出。 |
| **4 分钟展示片** | `video/纸上生花-交互式剪纸设计演示.mp4`（240.00s / 1920×1080 / 30fps / H.264+AAC），展示孔雀文生图保语义成形、原生团花、FLUX.2 klein 锦鲤写实、小狗/运河图生图、花猫交互精修（梅花→复原、蝴蝶复制错开保留两只、桥接、阴阳刻、方形轮廓、布景与导出）。配乐 Ripples — Kevin MacLeod (incompetech.com), CC BY 4.0。 |

## 快速开始

运行环境：Linux（本机 RTX 3090 实测，也支持 CPU 模式），Go 1.18+ 构建启动器，Python 3.10+ 用于深度学习图生图模式。视频已随仓库附带。Windows 离线包可参考 `run/使用说明.txt`。

```bash
# 1. 将所需模型放入 run/models/（模型文件较大，不纳入 Git，见下文）
# 2. 构建并启动本地服务（JianChun 为 Go 启动器，服务读取同目录 studio.html）
cd run
go build -o JianChun start.go        # 或使用仓库预编译的 run/JianChun（Git 忽略二进制）
./JianChun                           # 打开终端输出的本机地址（默认自动开浏览器）
```

- 打开页面后初始为空白画布；所有推理都在本机完成，无云端 API。
- 深度学习图生图（`/papercut`）需要 Python 依赖：`run/requirements-ai.txt`、`run/papercut_ai.py` 与 `run/papercut_ai_lib/`；详见 `run/使用说明.txt` 与 `docs/papercut-ai.md`。
- 写实图生图需要 `run/cuda/sd-cli`（stable-diffusion.cpp 构建）与 FLUX.2 klein 模型；`run/cuda` 与 `run/models` 被 `.gitignore` 忽略，需要按 `run/klein-models.json`、`run/models.json` 与下载脚本自行准备：

```bash
# Z-Image-Turbo 文生图 / AI 图生图（run/models/）
#   z_image_turbo-Q4_0.gguf（≈3.5GB）
#   Qwen3-4B-Instruct-2507-Q4_K_S.gguf（≈2.3GB）
#   ae.safetensors（≈320MB）
# FLUX.2 klein 4B 写实图生图（run/models/）
#   flux-2-klein-4b-Q4_0.gguf（≈2.46GB）
#   Qwen3-4B-Q4_K_M.gguf（≈2.50GB）
#   flux2-vae.safetensors（≈0.34GB）
# 可参考仓库里的 run/download-ai-assets.py、run/download-klein-assets.py 与 run/klein-models.json
```

## 目录结构

```
.
├─ run/                         # 整合版应用（主程序）
│  ├─ start.go                  # Go 本地服务：/generate /papercut /realpaper 等
│  ├─ studio.html               # 单文件交互编辑器（全部前端功能/内联 JS）
│  ├─ papercut_ai.py / papercut_ai_lib/   # 传统 AI 图生剪纸 Python 管道
│  ├─ t2i-ui/                   # 原生团花（可选）规范源码副本与说明
│  ├─ ai-ui/ real-ui/           # AI 图生/写实对话框的样式脚本源片段
│  ├─ 使用说明.txt              # 中文使用说明
│  └─ models/ cuda/ JianChun    # 运行资产（Git 忽略，体积大）
├─ app/                         # 早期 JianChun AI 2.0 基础快照（不参与当前主流程）
├─ docs/                        # 集成报告、AI 图生说明、实验文档
├─ video/                       # 4 分钟演示片、封面、分镜脚本、可复现录制/合成管线
├─ t2i方案实验评估报告.md       # 对同事 t2i 轮廓方案的实验评估与采纳建议
└─ .agents/review/              # 各阶段独立审核与实验材料（工作区过程材料，未纳入 Git 仓库）
```

## 使用与开发说明

- **默认模式不动**：页面初始空白；默认「自由富场景 + 保语义折剪」。原生团花（可选）与写实图生均为显式开启/独立按钮，不影响默认流程。
- **成形语义**：`圆形团花 / 方形窗花 / 左右对称` 与「外轮廓」「对称折叠」「折数 6/8/10/12/自动」「保语义/全幅」自由组合；保语义折剪保留中央主景（约 0.8R 内不折叠），仅外圈折成 n 重边饰并保证单一连通片。详见 `docs/integration-report.md`。
- **阴阳刻**：按用户确认的简单定义——整幅二值取反：背景变成纸面、原纸面位置镂空；再点一次还原，可撤销。
- **验证记录**：各阶段功能实现与实测记录见 `docs/integration-report.md`、`t2i方案实验评估报告.md`、`video/README.md` 与提交记录。
- **模型/推理运行时**：均为第三方权重/编译产物，不随代码仓库分发；许可与来源见 `run/models.json`、`run/klein-models.json` 及 `docs/`。

## 展示片

- 成片：`video/纸上生花-交互式剪纸设计演示.mp4`（约 70.1 MB）
- 封面：`video/封面.jpg`
- 分镜与逐字字幕：`video/分镜脚本.md`
- 可复现管线：`video/README.md`（Playwright 真实操作 + CDP 录制 + ffmpeg 合成 + 单曲配乐 Ripples）
