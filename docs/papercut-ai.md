# 纸上生花 图生剪纸 · 设计与使用说明

> 方向：基于深度学习的图生剪纸功能优化（最初在 worktree `ai-img2papercut` / 分支 `ai-img2papercut` 开发，基于 `pre-video-make` 的 `d62af09`）
> **整合状态**：已整合进 `feature/integrated`（worktree `.agents/worktrees/integrated`）。整合版本同时保留传统成形/对称（papercut-medallion）与灰度导引自然桥接（natural-bridging）；统一后的 `loadPic(src, cfg, cb)` 同时支持成形配置与载入回调。整合过程、功能矩阵与回归结果见 [docs/integration-report.md](integration-report.md)。
> 结论先行：**真实图片上传 → 深度主体分割（可选）→ 本地 Z-Image-Turbo img2img 艺术化 → 颜色感知二值化 → 孤岛清理与自然曲线搭桥 → 最小线宽 / 最小镂空可剪性修复 → 平滑 SVG → PNG/SVG/画布精修** 已端到端跑通；6 类真实照片全部得到「纸片连通 = 1、过细纸面占比 = 0、小镂空残留 = 0」的最终剪纸；原有文本生成、传统照片导入、编辑/撤销/导出/存工程未回归。

---

## 1. 现有实现分析与升级点

旧版「从照片制作」（`run/studio.html` 的 `loadPic` / `convert`，`app/studio.html` 为更旧基线）只有一条传统路径：

1. 把图片 letterbox 到 1024 画布并取灰度；
2. `mask = gray < 阈值`（默认 155，可反转）得到二值图；
3. 提供手绘镂空/连接、纹样贴图、细线检查与手工加固、导出像素轮廓 SVG。

问题：灰度阈值只是明暗切分，暗部糊成大块、亮部碎成噪点，既不像传统剪纸（无月牙/锯齿/云纹等造型语言），也几乎不可能直接剪出来（实测 UI 导入建筑照片得到 **1474 片**互不相连的纸片）。分支 `natural-bridging` 的 `organicBridge` 已证明「MST + 距离变换 + 三次贝塞尔」可以把手绘稿/阈值稿自动连成一体，但它仍以阈值稿为输入，无法解决「像剪纸」的根本问题。

本次升级把「艺术生成」交给本地已有的深度生成模型，把「像原图 / 像剪纸 / 能剪出来」拆成可测量、可修复的三段：

| 目标 | 负责阶段 | 可验证指标 |
|---|---|---|
| 像原图主体 | 可选深度主体分割 + img2img 初始化 + 提示词 | 保留主体姿态/特征/构图；生成前后人工对照；不强制量化相似度（见 §11） |
| 像传统剪纸 | Z-Image-Turbo img2img + 刻法/纹样提示词 | AI 艺术稿肉眼可见月牙纹、锯齿纹、云纹、水滴纹、鱼鳞/卷草、阴/阳刻块面 |
| 能剪出来 | 颜色感知二值化 + 连通优化 + 可剪性修复 + VTracer | 纸片数 = 1；过细纸面占比 = 0；小于最小镂空的孔 = 0；PNG/SVG 同时交付 |

旧传统路径**完整保留**（「从照片制作」按钮、阈值滑块、画布编辑、导出）；新增独立的「AI 图生剪纸 · 深度学习」对话框，并保留「对比传统模式」用于同图对照。

---

## 2. 模型与依赖选型

### 2.1 复用现有 Z-Image-Turbo img2img 作为核心生成模型（首选，零新增巨模型）

运行时已自带 `run/models/`（约 6.1 GB，模型文件不提交 git）：

| 文件 | 大小 | 角色 |
|---|---|---|
| `z_image_turbo-Q4_0.gguf` | 3,683,370,944 B | 6B 级 Z-Image-Turbo 扩散模型（Q4_0 GGUF），img2img 生成器 |
| `Qwen3-4B-Instruct-2507-Q4_K_S.gguf` | 2,383,309,920 B | 文本编码器（提示词理解强，对画面主体/纹样描述响应好） |
| `ae.safetensors` | 335,304,388 B | VAE |

`run/cuda/sd-cli` 已支持 `-i <init> --strength <s>`；本管线通过子进程调用，不修改模型与推理引擎。实测 RTX 3090、768×768、8 步、`--cfg-scale 1`，单次 img2img **约 9.2–10.1 s**。`--strength 0.90` 是质量/忠实度的甜点：0.92 也能出好的剪纸；0.84 时模型基本只给原照片加红色轮廓（见 §10.4 自动降级与局限）。

**为什么首选它而不是 SDXL + ControlNet + 剪纸 LoRA + IP-Adapter：**

- 本机 `huggingface.co` / `hf-mirror` 不通、civitai 不可达，SDXL 基模 + ControlNet（HED/Lineart/Depth/Canny 多份）+ 通用剪纸 LoRA 需 >10 GB 磁盘与多次不确定下载，超出本次磁盘预算且难以保证剪纸张力；
- Z-Image-Turbo 是较新的现代 DiT 系模型，`Qwen3-4B` 文本编码器对「月牙纹/锯齿纹/阴刻/阳刻」等传统语汇响应很好，img2img 在 strength 0.90 时对构图的重绘能力已实测足够；
- 它已经随产品分发、免下载、免额外显存（与现有文本生成共用同一套权重），启动服务和首次加载成本为零；
- 选型原则是「可运行、有效果」，不机械堆模型；后续可平滑替换/增补 ControlNet（见 §11 第三阶段）。

### 2.2 可选的深度主体分割：torchvision DeepLabV3-MobileNetV3-Large（COCO/VOC）

- 权重：`deeplabv3_mobilenet_v3_large-fc3c493d.pth`，**44,356,159 B（约 42 MB）**，官方 `download.pytorch.org` 下载（本环境约 2 分钟）；放在 `run/models/torch_cache/`（通过 worktree 的 `run/models` 映射到共享 `run/models`，不提交 git）。
- 推理：CPU，输入长边 640（保持长宽比、32 对齐），`alpha = 1 − P(background)`（21 类 VOC/COCO 中任何前景类都算主体），后处理去掉低置信雾状区域与小碎块，缩回原图分辨率。
- 显存/耗时：0 GPU 显存；本环境首次加载 + 推理约 3–4 s（含 torchvision 导入），同进程复用后约 0.8 s/张；`papercut_ai.py` 为单次 CLI 进程，故每请求约 2.8–4.0 s。
- 何时接受分割：alpha>0.35 的主体覆盖率在 **[15%, 92%]** 才用于 img2img 初始化图（主体置于 84% 白底留白画布）。覆盖率过低（花卉特写 13%、建筑/风景 0–9%）时判定「模型只认出了局部物体或语义类别不在词表」，**自动放弃去背景、保留原图构图继续生成**，并给出明确警告；分割失败/缺少权重同样降级，不阻断闭环。
- 为什么不用 rembg/U2Net/ISNet ONNX：GitHub release 在本环境实测仅约 30–60 KB/s（176 MB 需近 1 小时），onnxruntime wheel 也下载缓慢；DeepLabV3 MobileNetV3 仅 42 MB、来自 PyTorch 官方 CDN，已满足「可选去背景」需求。`run/download-ai-assets.py` 可复现下载并做 SHA-256 校验；如需更高精度的发丝/动物边缘，可在第三阶段换成 BiRefNet（约 0.9 GB，ModelScope 可得时）并复用同一降级接口。

### 2.3 其他依赖

- `vtracer==1.0.0`（PyPI，Rust 矢量器，约 2 MB wheel）：`Config.bw()` 预设、spline 模式，把 1024 二值 mask 描成平滑曲线；不可用时自动回退到 OpenCV 轮廓 + Chaikin/Catmull-Rom 的纯 Python 矢量器。
- 其余复用运行时已有的 `numpy 1.22 / opencv 4.7 / scipy 1.11 / Pillow 9.2 / torch 2.1 / torchvision 0.16`；**没有升级 numpy/torch**。
- 依赖清单：`run/requirements-ai.txt`。本次只新增 `vtracer` 一个 pip 包和 42 MB 分割权重，磁盘增量 < 100 MB（review 产物另约 43 MB，按需清理）。

### 2.4 显存 / 磁盘 / 并发

- 显存：生成仍由 `sd-cli` 独占，实测单张 768/8 步稳定；没有常驻 Python 模型进程（每个请求一个短生命周期 Python，sd-cli 子进程结束即释放）。CPU 内存峰值约 1–1.5 GB（PyTorch + 1024 数组）。
- 并发：Go 端 `/papercut` 与 `/generate` **共用同一把信号量锁**，同时只跑一个 GPU 任务；第二个请求立即返回 HTTP 409 + 中文提示。Python 侧还加了 `sd-cli` 超时（默认 180 s，Go 总超时 240 s）、`start_new_session` + 进程组回收、请求结束 `defer os.RemoveAll(jobDir)`。
- 磁盘：当前 `/root/shared-nvme` 30 GB 可用，`/tmp` 28 GB 可用；没有下载 SDXL 等大模型。`run/models/`、`run/cuda`、`run/JianChun`（构建产物，本地 exclude）不入库。

---

## 3. 系统架构与数据流

```
浏览器 studio.html（新增 AI 对话框）
   │ POST /papercut  X-Local + Origin + JSON{image(dataURL), 参数}
   ▼
Go 启动器 run/start.go  handlePapercut
   │ 校验 token/Origin/参数 → base64 解码 → 临时目录 input.*
   │ exec python3 run/papercut_ai.py --input … --out-dir … --json-out … --data-urls …
   ▼
Python 管线 run/papercut_ai.py + papercut_ai_lib/
   ├─ imaging.load_rgb / letterbox               原图、EXIF、任意长宽比 → 方形留白构图
   ├─ segment.foreground_alpha (可选)            DeepLabV3-MobileNetV3 → 主体 alpha → 84% 留白 cutout
   ├─ prompts.build_prompt                        刻法/纹样/补充描述/是否去背景 → 提示词
   ├─ run_sd_cli (cuda/sd-cli img2img)            Z-Image-Turbo 768×768、8 步、strength 0.90
   ├─ imaging.binarize_art                        CIELAB a* 红度 + Otsu → 1024 bool mask（含暗度降级）
   ├─ topology.plan_and_bridge                    去噪点/远小岛 → Voronoi 间隙候选 → Prim MST → 三次贝塞尔带宽搭桥
   ├─ topology.repair_thin                        开运算找过细像素 → 仅对过细区域局部膨胀 → 直至稳定（最多 2 轮）
   ├─ topology.fill_small_holes                   背景 4 连通域 → 最大内切圆直径 < 最小镂空 → 填充
   ├─ vectorize.vectorize                         VTracer spline/bw → 重着色 SVG（可选透明背景）
   └─ 渲染：1024 抗锯齿成品 PNG / 二值 mask PNG / 各阶段缩略图 / metrics.json / result.json(dataURL)
   ▼
Go 读取 result.json 原样流回浏览器（约 1.4 MB/次，含 6 张阶段图 dataURL、finalPng、maskPng、SVG、指标）
```

文件职责：

| 文件 | 说明 |
|---|---|
| `run/papercut_ai.py` | CLI 入口 + 管线编排（约 520 行）；也被 Go 调用 |
| `run/papercut_ai_lib/prompts.py` | 刻法/纹样/补充描述 → 提示词，纸色/背景预设与色值校验 |
| `run/papercut_ai_lib/segment.py` | DeepLabV3-MobileNetV3 主体 alpha、置信度后处理、缺失时抛 `SegmentationUnavailable` |
| `run/papercut_ai_lib/imaging.py` | 解码/EXIF/letterbox/cutout、Lab 二值化、抗锯齿渲染、dataURL/缩略图 |
| `run/papercut_ai_lib/topology.py` | 连通域、孔洞测量、过细检测与局部加粗、Voronoi 间隙、Prim MST、端点综合评分、三次贝塞尔带宽桥、super-sampled 栅格化、指标 |
| `run/papercut_ai_lib/vectorize.py` | VTracer 调参封装 + SVG 重着色/背景 rect + OpenCV/Chaikin 回退 |
| `run/start.go` | `/papercut` 路由与校验、共享锁、超时、Python 子进程、错误转换；`/generate` 保留；`LOCAL_TOKEN` 改为全部替换（页面有两处注入） |
| `run/studio.html` | 新增入口按钮、左栏卡片、AI 对话框、阶段缩略图/大图/指标/导出/载入画布；统一为 `loadPic(src, cfg, cb)`：`cfg` 为可选传统成形配置，`cb` 为可选载入完成回调（旧的无参/单参调用保持兼容） |
| `run/ai-ui/{ai.css,ai.html,ai.js,apply_ui.py}` | 新增 UI 的可读源文件；`python3 run/ai-ui/apply_ui.py` 幂等嵌入 `studio.html` |
| `run/ai-ui/e2e_papercut_ui.py` | Playwright 真实 UI 回归脚本（上传→生成→导出→载入→撤销→传统导入→文本生成） |
| `run/requirements-ai.txt` / `run/download-ai-assets.py` | 依赖清单与可选分割权重下载（SHA-256 校验、断点续传） |
| `run/JianChun` | 用 `/usr/local/go/bin/go build -o JianChun start.go` 重建的启动器（被 git ignore，不提交） |

---

## 4. 算法细节

### 4.1 输入预处理

- `PIL.ImageOps.exif_transpose` 校正手机照片方向；RGBA/P 合成到白底；限制解码像素 ≤ 36 MP，拒绝非 JPEG/PNG/WebP；Go/Python 双重限制 ≤ 15 MB。
- 任意长宽比：**contain letterbox 到方形**（生成尺寸 768 或 1024），原图/最终成品统一 1024×1024；白底留白让提示词「四周留白、纯白背景」有明确指向，不裁切主体。
- 去背景启用且分割可信时：对原分辨率 RGB×alpha 裁剪 bbox（外扩 2%），等比缩放到 84% 画布居中，以柔和 alpha 合成到白底，作为 img2img 初始图（`init.png`）。`02_subject.png` 作为阶段图展示；`02_subject_mask.png` 另存 alpha。

### 4.2 提示词组装（`prompts.py`）

固定前缀：「中国传统单色剪纸艺术，纯白背景，纯红色剪纸。」+ 主体句 + 刻法句 + 纹样句 + 风格尾句。始终要求模型生成**红纸**（便于用 a* 通道稳定提取），纸色/背景色在最终渲染和 SVG 中替换，不需要为每个颜色重新生成。

- 刻法：
  - **阳刻 `yang`**：保留红纸构成流畅相连的线条与轮廓、粗细均匀彼此连接、背景大面积镂空、月牙/锯齿点缀；
  - **阴刻 `yin`**：红纸饱满厚重、外轮廓完整、内部镂空月牙/锯齿/水滴/云纹、块面简洁有力；
  - **阴阳结合 `yinyang`**：外轮廓主要块面 + 内部月牙/锯齿/柳叶/云纹/水滴镂空、线条相连、块面与镂空均衡、独立团花纹样；
  - **智能 `smart`**：由旧版灰度阈值覆盖率做轻量启发式：暗部占比 >55% → 阴刻；<20% → 阳刻；否则阴阳结合；结果记录在 `prompt.smart_auto` 与返回的 `prompt.mode`。
- 纹样细节（0.2–1.0，默认 0.62）：<0.34 简洁留白少量月牙锯齿；0.34–0.72 适度月牙/锯齿/云纹/柳叶；>0.72 繁复密集的月牙/锯齿/鱼鳞/卷草/水滴纹。值随 `--decoration` 并进入提示词。
- 补充描述（可选，≤120 字，Go 校验 ≤200 rune）插在主体句最前面；为空时用通用「完整呈现照片中的主体与场景，忠实保留姿态、轮廓与主要特征」。
- 是否使用主体 cutout：去背景成功时追加「只表现照片中的主体，主体之外的背景完全留白，不添加额外场景或元素」；否则追加「把背景概括为与主体相呼应的剪纸纹样，不改变主体数量与位置」。
- 尾部统一：「平面剪影，锐利清晰，无渐变无阴影无立体感，无多余文字，红纸与背景只有纯红和纯白两种颜色」。

### 4.3 img2img 生成（`run_sd_cli`）

实际命令（参数来自请求，示例默认）：

```
./cuda/sd-cli --diffusion-model models/z_image_turbo-Q4_0.gguf \
  --llm models/Qwen3-4B-Instruct-2507-Q4_K_S.gguf --vae models/ae.safetensors \
  --cfg-scale 1 --steps 8 -W 768 -H 768 -s <seed> --mmap --sampling-method euler -t 12 \
  -i <out_dir>/init.png --strength 0.90 -p "<提示词>" -o <out_dir>/03_ai_art.png
```

- `--seed -1` 时从 `SystemRandom` 取 0..2^31−1；响应中记录实际种子便于复现。`--size` 支持 512/640/768/1024；`--steps` 1–16；`--strength` 0.50–0.98（UI 0.70–0.96，默认 0.90）；默认线程 12（上限 CPU 核数）。
- 启动前校验三个模型文件存在且字节数精确匹配；失败时把 `sd.log` 末尾写入中文错误（不泄露超长日志）。日志留在 job 目录（请求结束后清理），Go 同时在标准输出打印 `[papercut] ok in …` 摘要。
- `--art <已有艺术稿>` 是调试/离线回归入口：跳过 GPU 与分割，直接复用艺术稿走二值化→拓扑→矢量化，用于无 GPU 环境测试后处理；正常请求不会使用。

### 4.4 颜色感知二值化（`imaging.binarize_art`）

AI 艺术稿是「红纸 + 纸纹浮雕 + 轻微投影 + 浅色背景」，不能全图阈值：

1. 转 CIELAB；红纸在 a*（红-绿轴）上高度正偏，白/米白背景、纸纹高光、灰色投影、JPEG 噪声接近中性。构造  
   `score = a* + 0.12 × (85 − L*)`（少量暗度项保留深红笔画、压低粉色阴影）。
2. `GaussianBlur(σ=1.15)` 抑纸纹；用 0.2%–99.8% 分位归一化到 uint8 后做 **Otsu**，再映射回实数阈值；把 score 图三次插值平滑上采样到 1024，在 1024 上按同一阈值切分 → 边界平滑、非 768 最近邻放大锯齿。
3. 去掉面积 <8 px 的 JPEG 振铃孤立点（后续拓扑阶段还有完整噪点规则）。
4. **暗度自动降级**：若红度提取覆盖率 <1.2%（无红纸）或 >86%（退化），或红度覆盖率 <10% 且暗度法覆盖率在 6%–86% 且明显大于红度法（>1.8×），改用 `dark = (100 − L*) + 0.35×a*` 的 Otsu 结果并标记 `method = lab-darkness-fallback`。典型场景：strength 太低模型仍保留黑色毛发/衣服，红度法只剩描边 → 自动切成完整暗部剪影（§10.4）；warnings 会提示提高艺术化程度到 0.90。

样例（花）：阈值 a*≈32.8，红度覆盖率 0.219，a* 范围 [−10, 75]，L* [33.3, 100]。

### 4.5 连通性：孤岛分类 + 自然曲线搭桥（`topology.plan_and_bridge`）

**定义**：纸面连通域用 8 连通（对角接触算连通；后续局部加粗保证对角处也成为有宽度的实体）；孔洞用背景 4 连通且不接触画布边界。以下像素阈值均为 1024 工作分辨率。

1. **去噪 / 远小岛**：主片 = 最大连通域。`tiny_area = max(18, 0.00028×N²) ≈ 293 px`（约 19 px 直径）。面积 <12 px 的噪点一律删除；面积 <293 px 且到主片距离 >10 px 的小岛视为「远小岛/低重要性」删除；小但贴近主片（距离 ≤10 px）保留并用短桥接上。这样不会无脑删大孤岛（眼睛、花瓣、屋顶等）——它们全部通过桥接保留。`--no-force-connected` 时不做任何桥接，只清极小噪点，结果仍多片时返回警告提示用手绘连接笔；适合想手工控制桥位的高级用户。
2. **Voronoi 间隙候选**：对非纸面做 `distance_transform_edt(~mask, return_indices=True)`，每个背景像素记住最近纸片及其标签；扫描 4 个前向邻域中最近标签不同的像素对，`gap = d_A + d_B + step`，每个无序片对保留最小 gap 与两侧最近纸面接触点。这等价于在背景里切出两片纸的 Voronoi 边界，天然找到最近可连处。
3. **Prim 最小生成树**：从最大片开始，以 gap 最小为键弹出，连接尚未并入的片，直到全部入树（即「桥长总和/新增材料」优先的最小生成树）。若极端形状导致 Voronoi 邻接图不连通，回退到边界点采样的最近距离补边。
4. **端点综合评分**（每条 MST 边）：在碰撞点局部窗口（R = gap×0.9+28，逐次翻倍直至取到两侧边界点）内，对两侧边界各均匀采样 ≤160 点，计算距离矩阵；只考虑 `d ≤ dmin + min(20, max(3.5, dmin×0.38))` 的候选对，选
   `score = 0.82 × (min(thickA, 9) + min(thickB, 9)) − 0.85 × (d − dmin)` 最大者。
   其中 `thick` 是距离变换（半纸宽）在 13×13 邻域的局部最大值：**优先把桥接到较厚、较稳的纸面**，同时避免为凑厚度而绕远路；`thickA/B` 也决定桥根半径（附着处自然加粗成小三角根，不突兀）。
5. **自然三次贝塞尔带**：
   - 求两端的局部外法线（5 px 内纸面质心反向），与直连方向混合得到离开/进入方向 `uA,uB`；
   - 根点沿内法线向纸内嵌入 `e=clip(0.72×thick,1.2,5.5)` px，保证与纸面实体重叠、不留发丝缝；
   - 控制点 `P1 = P0 + uA×span×c1 + perp×bow`，`P2 = P3 + uB×span×c2 + perp×0.9×bow`；`c1,c2∈[0.33,0.42]`，`bow` 由端点坐标确定性哈希决定方向与幅度（短桥最多 ~±0.3×span，长桥受限），所以同一图同一参数桥形可复现；
   - 半径沿曲线变化：中段 `rMid = clip(1.85+0.013×min(gap,130), 1.9, 3.45)×widthScale`，两端口 `rRoot = clip(0.72×thick, 2.2, 5.8)×widthScale`，用 `(1−t)^2.8 / t^2.8` 平滑过渡——**中间略细、两端加粗**，既自然又稳固；
   - `widthScale = clip(0.55+0.45×bridge_strength, 0.5, 1.75)`，并强制 `rMid ≥ min_width_px/2 + 0.35`、`rRoot ≥ rMid`，所以桥的宽度**不低于用户最小线宽**（实测样本桥宽范围约 3.8–10.9 px @1024）。
6. **栅格化**：每条桥的采样点在 3× 超采样画布上用 `cv2.circle(…, LINE_AA)` 画圆并集，再 `INTER_AREA` 缩回 1024，取覆盖率 ≥0.40 为纸；OR 回 mask。随后重新检测连通域，若仍 >1 则进入下一轮（最多 3 轮），直到 1 片。
7. **统计**：返回 `before/after`、桥数、总弧长、桥宽 min/max、每条桥端点/间隙/长度/宽度/控制点（最多记录 40 条）、删除小岛列表与面积、总耗时（ms）。

> 关于「沿原稿灰度暗线/轮廓方向延伸」：`topology._GuideRouter` 已实现灰度引导加权的局部 Dijkstra 路径 + Chaikin 平滑接口（可把 Canny/暗线图作为 `guide` 传入，并由 `bridge_strength` 控制引导强度），但本轮真实样张中 `guide=None`，即**默认只用厚度/长度/法线/自然弓形**；原因是照片的边缘图噪声大、容易把桥拽成折线，而实测默认桥形已自然融合。该接口保留给第三阶段的语义引导（例如把桥对齐到原图枝干/轮廓线）并需配合栅格回检启用，文档不把它算作已交付效果。

### 4.6 物理可剪性修复

**毫米→像素换算**：成品画布 1024 px 对应用户给的成品边长 `size_cm`：

```
px_per_mm = 1024 / (size_cm × 10)
min_width_px = min_width_mm × px_per_mm
min_hole_px  = min_hole_mm  × px_per_mm
```

默认 21 cm（约 A4 短边/常见团花尺寸）：`px_per_mm = 4.876`，0.6 mm → 2.93 px，1.5 mm → 7.31 px。UI 三个数值（最小线宽/最小镂空/成品边长）均可调；30 cm 时 1 mm = 3.41 px。

**(a) 过细纸面检测**：做半径 r 的圆盘开运算，`thin = mask & ~opening(mask, disk(r))`。r 取满足 `2r+1 ≥ min_width_px` 的最小整数：`r = max(1, ceil((min_width_px − 1)/2))`。被开运算削掉的像素就是局部宽度不足 2r+1 px 的区域（含尖锐凸角）；`thin_ratio = thin_px / paper_px` 作为「过细占比」。

**(b) 局部加粗（不是全局膨胀）**：只对 `thin` 像素做圆盘 r 膨胀，`grow = dilate(thin, r) & ~mask`，再并回纸面；厚纸区域不参与、不改变；重复迭代直到开运算稳定，最多 10 次/轮，最多 2 轮（轮间穿插填孔）。所以 1–3 px 的发丝刺/细线会被局部「补厚成有圆头的纸筋」，而大片纸面保持原轮廓与尺寸。代价是尖锐三角尖端略变圆钝（传统剪纸本身也忌讳过细过尖，属于可接受折中）。记录 `thin_px_before/after`、`thickened_px`、迭代次数。由于像素离散，实际保证宽度是 `2r+1 px`，可能略高于目标（例：30 cm / 1.0 mm → 3.41 px → r=2 → 实际约 5 px = 1.46 mm）；这是偏保守的可剪性取舍，指标与目标值都会在响应中给出。

**(c) 小镂空填充**：对每个不触边的背景 4 连通域，在 crop 上做距离变换，**最大内切圆直径 = 2 × max(DT)**，代表能在此孔里落下的最大圆刀直径。直径 < `min_hole_px` 的孔整孔填成纸；长而窄的缝（内切圆很小）也会被填，因为实际下刀同样难以清出。记录 `holes_before/after`、`small_holes_before/after`、`filled`、`filled_area`；填孔只增加纸，不会破坏连通性；填孔后如仍有孔不达标，第二轮会继续（实测二轮后 residual=0）。`--min-hole-mm 0` 可关闭填孔；`--min-width-mm 0` 可关闭加粗（UI 最小 0.2 mm）。

最终 `--min-width-mm 0.6 / --min-hole-mm 1.5 / size 21 cm` 下，6 个样本的 `thin_ratio_after = 0.00000`、`small_holes_after = 0`、`components = 1`。

### 4.7 矢量化（`vectorize.py`）

- 输入最终 1024 mask（纸=黑、底=白灰度 PNG，符合 VTracer `bw` 预设「描暗色」的方向）。
- VTracer 1.0.0 配置：`Config.bw()` 基础上 `mode='spline'`, `hierarchical='stacked'`, `filter_speckle=2`, `corner_threshold=62`, `length_threshold=3.5`, `splice_threshold=45`, `max_iterations=10`, `path_precision=2`。`corner_threshold=62` 保留传统刀口的尖角，`splice_threshold=45` 让长曲线更顺，`filter_speckle=2` 避免吞掉真实小孔/小耳朵；连通性与可剪性已经由前面的二值修复保证，矢量器无需再兜底拓扑。
- 输出：把 VTracer 的 `<path fill="#000000" …/>` 重着色为纸色，包一层 `viewBox="0 0 1024 1024"` 与可选背景 `<rect>`；透明背景时不加 rect。VTracer `stacked` 会把外轮廓与全部孔洞合成到**一个复合 `<path>`**（所以 `svg_paths=1` 不代表只有一条轮廓，孔洞作为反向子路径存在，渲染器按 nonzero 规则挖空）。文件约 34–82 KB。
- 回退：VTracer 缺失/异常时 `_fallback_paths` 用 `findContours(RETR_CCOMP)` + `approxPolyDP` + Chaikin 平滑 + Catmull-Rom 三次曲线生成 `fill-rule="evenodd"` 的 SVG，并在 warnings 里说明。
- 回检（花样例，透明背景 SVG 在 Chromium 中按 1024×1024 截图二值化）：与最终 mask 的 **IoU = 0.9733**，栅格化纸片数 **1** = mask 纸片数 **1**（差异仅来自样条平滑与抗锯齿阈值，无断片、无新增孤岛）。UI 实际下载的 `纸上生花.svg`（54–57 KB）可独立打开。

### 4.8 指标定义（`metrics` / `summary`）

| 指标 | 定义 |
|---|---|
| `components_before` / `components_after` | 原始二值 mask 的 8 连通纸片数 / 最终 mask 的 8 连通纸片数（目标 1） |
| `paper_ratio` / `paper_ratio_raw` | 最终 / 原始二值纸面像素占 1024² 比例 |
| `thin_ratio_before/after` | 开运算削掉的过细像素 / 纸面像素（r 按最小线宽换算） |
| `ridge_p5_mm` / `ridge_median_mm` | 距离变换局部极大（近似骨架）处 `2×DT/px_per_mm` 的 5% 分位与中位数（诊断用；包含圆头、尖端等离散效应，不替代 `thin_ratio` 的硬判据） |
| `holes_before/after` | 背景 4 连通、不触边的孔数（原始 / 最终） |
| `small_holes_before/after` | 内切圆直径 < `min_hole_px` 的孔数 |
| `bridges` / `bridge_length_px` / `bridges_detail` | MST 选中的桥条数、总弧长、每桥端点/间隙/长度/中段宽/根宽/弓高 |
| `bridge_width_min_px/max_px` | 所有桥的最小/最大设计宽度（含根→中段插值） |
| `removed_islands` / `removed_area_px` | 删除的噪点+远小岛数量与面积 |
| `thickened_px` / `filled_holes` / `filled_area` | 局部加粗新增像素、填充孔数/面积、迭代次数 |
| `timings` | load/seg/gen/binarize/bridge/cuttability/vector/total（ms；total 另存秒） |
| `vector` | 后端（vtracer/opencv-fallback）、复合路径数、SVG 字节数、耗时、告警 |
| `stages` / `stageImages` | 阶段 key/标签/文件；带 `--data-urls` 时内嵌缩略图 dataURL（原图/主体/AI 稿 640 JPEG q90，二值/拓扑/成品 640 PNG；final 为 1024 全尺寸 PNG） |

---

## 5. 命令行与参数

```bash
cd run
python3 papercut_ai.py --input photo.jpg \
  --prompt "戴墨镜的年轻女子，肩前捧着一束白色小花" \
  --mode smart --decoration 0.62 --strength 0.90 --steps 8 --size 768 --seed -1 \
  --out-dir /path/to/out --json-out /path/to/out/result.json --data-urls \
  --paper-color '#c9271c' --bg-color '#fffdf7' \
  --min-width-mm 0.6 --min-hole-mm 1.5 --size-cm 21 \
  --remove-bg --force-connected --bridge-strength 1.0
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--input` | 必填 | JPEG/PNG/WebP 路径 |
| `--out-dir` | 临时目录 | 输出：`01_original.png`、`02_subject.png`(可选)、`init.png`、`03_ai_art.png`、`04_binary.png`、`05_topology.png`、`06_final.png`、`final_mask.png`、`final.svg`、`compare_traditional.png`、`_binary_mask.png`、`metrics.json`、`sd.log` |
| `--json-out` / `--data-urls` | 关 | 写完整结果 JSON / 内嵌阶段图、finalPng、maskPng、svg、traditionalPng（Go 调用时启用） |
| `--prompt` | 空 | 可选补充描述（≤260 字，Go 限制 200 rune/UI 限制 120 字符） |
| `--mode` | `smart` | `smart / yang / yin / yinyang` |
| `--decoration` | `0.62` | 纹样细节 0–1（UI 0.20–1.00） |
| `--strength` | `0.90` | 艺术化程度 0.50–0.98（UI 0.70–0.96；推荐 0.88–0.94） |
| `--steps` / `--size` | `8` / `768` | 步数 1–16；生成尺寸 512/640/768/1024 |
| `--seed` | `-1` | 0–2147483647，-1 随机 |
| `--threads` / `--timeout` | `12` / `180` s | sd-cli 线程 / 超时 |
| `--remove-bg` / `--no-bg` | 启用 | 深度主体分割；失败/不可信自动降级并警告 |
| `--force-connected` / `--no-force-connected` | 启用 | 强制所有保留孤岛搭桥直到 1 片 / 不搭桥只清噪点并报告剩余片数 |
| `--bridge-strength` | `1.0` | 0.3–2.5（UI 0.5–2.0）：控制桥宽/根粗/弓形幅度 |
| `--min-width-mm` | `0.6` | 最小纸线条宽 mm（0 关闭） |
| `--min-hole-mm` | `1.5` | 最小镂空内切圆直径 mm（0 关闭） |
| `--size-cm` | `21` | 成品边长 cm → px/mm |
| `--paper-color` / `--bg-color` | `#c9271c` / `#fffdf7` | 纸色；背景 `#rrggbb` 或 `transparent` |
| `--art` | 空 | 调试：复用已有艺术稿跳过 GPU/分割 |
| `--sd-cli` | `run/cuda/sd-cli` | 覆盖推理引擎路径（测试用） |

退出码：0 成功；1 管线错误（若给了 `--json-out` 写入 `{"ok":false,"error":"…"}`，stderr 同时 `PAPERCUT_ERROR: …`）；2 argparse 参数错误。stdout 默认输出不含大 dataURL 的结果摘要。

---

## 6. Go HTTP API：`POST /papercut`

- 仅 `POST`，要求 `Host=127.0.0.1:<port>`（外层统一校验）、`X-Local: <页面注入的 48 hex token>`、`Origin: http://127.0.0.1:<port>`；否则 403。`/generate` 行为不变。
- 请求体 `Content-Type: application/json`，上限 28 MB（原图 ≤15 MB）；与 `/generate` 共用 GPU 锁。

请求字段：

| 字段 | 类型 | 必填/默认 | 说明 |
|---|---|---|---|
| `image` | string | 必填 | `data:image/jpeg|png|webp;base64,…` 或裸 base64 |
| `description` / `prompt` | string | `""` | 可选补充描述；`prompt` 为别名（优先 `description`） |
| `mode` | string | `smart` | `smart/yang/yin/yinyang` |
| `decoration` | number | `0.62` | 0–1 |
| `strength` | number | `0.90` | 0.50–0.98（UI 发 0.70–0.96） |
| `steps` | int | `8` | 1–16 |
| `size` | int | `768` | 512/640/768/1024 |
| `seed` | int | `-1` | -1 随机，0–2147483647 |
| `removeBg` | bool | UI 发 `true` | 是否尝试深度主体分割 |
| `forceConnected` | bool | UI 发 `true` | 是否强制搭桥连通 |
| `bridgeStrength` | number | `1.0` | 0.3–2.5 |
| `minWidthMM` | number | `0.6` | 0–8 |
| `minHoleMM` | number | `1.5` | 0–20 |
| `sizeCM` | number | `21` | 5–120 |
| `paperColor` | string | `#c9271c` | `#rrggbb` |
| `bgColor` | string | `#fffdf7` | `#rrggbb` 或 `transparent` |

成功响应 `200 application/json`（约 1.4 MB）：

```jsonc
{
  "ok": true, "version": "1.0.0", "warnings": ["…"],
  "prompt": {"prompt": "完整提示词…", "mode": "yinyang", "mode_label": "阴阳结合", "decoration": "mid", "smart_auto": "yinyang"},
  "params": {"mode":"smart","strength":0.9,"steps":8,"size":768,"seed":357427625,"decoration":0.62,"remove_bg":true,"force_connected":true,"bridge_strength":1.0,"min_width_mm":0.6,"min_hole_mm":1.5,"size_cm":21.0,"paper_color":"#c9271c","bg_color":"#fffdf7","work_size":1024,"extra_prompt":"…"},
  "source": {"width":768,"height":768,"letterbox":{…}},
  "segmentation": {"attempted":true,"accepted":true,"coverage":0.3805,"model":"DeepLabV3-MobileNetV3 (COCO/VOC)","cutout":{…}},
  "init": {"source":"z-image-turbo-img2img","init":"subject-cutout-white","strength":0.9,"steps":8,"seed":357427625,"size":768,"seconds":9.4},
  "model": {"generator":"Z-Image-Turbo (Q4_0 GGUF, img2img via stable-diffusion.cpp)","text_encoder":"Qwen3-4B-Instruct-2507 (Q4_K_S GGUF)","vae":"ae.safetensors","segmentation":"torchvision DeepLabV3-MobileNetV3 (COCO/VOC, optional)","vectorizer":"VTracer 1.0.0 (spline, bw preset)"},
  "summary": {"components_before":7,"components_after":1,"paper_ratio":0.3539,"paper_ratio_raw":0.3499,"thin_ratio_before":0.00013,"thin_ratio_after":0.0,"holes_before":135,"holes_after":108,"small_holes_before":27,"small_holes_after":0,"bridges":5,"bridge_length_px":111.8,"removed_islands":1,"thickened_px":87,"filled_holes":27,"min_width_mm":0.6,"min_hole_mm":1.5,"size_cm":21.0,"px_per_mm":4.876,"min_width_px":2.93,"min_hole_px":7.31,"ridge_p5_mm":1.64,"ridge_median_mm":3.77,"gen_seconds":9.4,"total_seconds":15.63,"svg_paths":1,"svg_bytes":51427,"vector_backend":"vtracer"},
  "metrics": {"raw": {…}, "bridged": {…}, "final": {…}, "binarization": {…}, "bridges": {…}, "thin_repair": {…}, "hole_fill": {…}, "vector": {…}},
  "timings": {"load_ms":23,"seg_ms":3291,"gen_ms":9400,"binarize_ms":166,"bridge_ms":334,"cuttability_ms":163,"vector_ms":137,"total_ms":15630,"total_sec":15.63},
  "stages": [{"key":"original","label":"原图","path":"01_original.png","mime":"image/jpeg","size":640}, …],
  "files": {"final_png":"06_final.png","final_svg":"final.svg","mask_png":"final_mask.png","traditional_png":"compare_traditional.png", …},
  "stageImages": [{"key":"original","label":"原图","dataUrl":"data:image/jpeg;base64,…"}, {"key":"subject",…}, {"key":"art",…}, {"key":"binary",…}, {"key":"topology",…}, {"key":"final",…}],
  "finalPng": "data:image/png;base64,…",   // 1024 抗锯齿成品（透明背景时 RGBA）
  "maskPng": "data:image/png;base64,…",    // 1024 黑白二值 mask（黑=纸），供载入画布精确还原
  "svg": "<?xml …><svg viewBox=\"0 0 1024 1024\">…</svg>",
  "traditionalPng": "data:image/png;base64,…",  // 旧灰度阈值 155 的对比图（640 缩略图）
  "paperColor": "#c9271c", "bgColor": "#fffdf7"
}
```

错误响应统一 JSON `{"ok":false,"error":"中文说明"}`：

| HTTP | 场景 |
|---|---|
| 400 | JSON/参数非法、格式不支持、base64 解码失败、缺图、图片过小等 |
| 403 | 非 POST、token/Origin 不符 |
| 409 | 已有生成/AI 剪纸任务运行中（锁被占用） |
| 413 | 原图 >15 MB |
| 422 | Python 管线返回业务错误（模型/引擎失败、二值化无纸面等），`error` 为友好中文（如「AI 艺术化生成超时…」「模型文件缺失或不完整：…」） |
| 500 | 脚本缺失、临时目录不可写、管线崩溃（附日志末尾 ≤240 字符） |
| 504 | Go 240 s 总超时 |

无 GPU/无 Python 的旧安装仍可打开页面、使用文本生成（若模型在）与传统编辑；只有点击 AI 图生剪纸会得到明确错误提示，不影响旧功能。

---

## 7. 前端 UI 说明（`run/studio.html`）

- **入口**：顶部栏新增红色渐变按钮 `#aiEntry`「🧠 AI 图生剪纸 · 深度学习」（1600×1000 下始终可见，x≈811, y≈16, 201×40）；左侧栏「从照片制作」上方新增 `.aiAsideCard`（含 `.aiOpen` 按钮），滚动可见。点击任一入口打开原生 `<dialog id="aiDialog">`（模态、Esc/遮罩/✕ 关闭）。
- **布局**：1600×1000 下对话框 1280×917，顶部渐变标题带，主体两栏：左 372 px 参数区（可滚动），右自适应结果区。实测 `document.documentElement.scrollWidth = 1600 = innerWidth`，无横向溢出；「生成 AI 剪纸」按钮 y≈786–831，完整在视口内。标题/说明/按钮层级清晰，未改动原有元素 id 与主界面布局（仅新增节点与 `loadPic` 可选回调）。
- **左侧控件**：拖放/点击上传（预览缩略图、文件名、大小、分辨率、更换图片）；补充描述 textarea；刻法下拉（智能/阴阳结合/阳刻/阴刻）；纹样细节滑块（20–100%，默认 62%）；艺术化程度滑块（0.70–0.96，默认 0.90）；去除背景勾选；强制连通·自动搭桥勾选；最小线宽 mm（默认 0.6）、最小镂空 mm（默认 1.5）、成品边长 cm（默认 21）；纸色预设（中国红/朱砂红/墨黑/泥金/素白）；背景色预设（米白宣纸/纯白/墨蓝展板/暖麻/透明输出）；高级参数折叠（搭桥强度 0.5–2.0、随机种子、采样步数 6/8/10/12、生成尺寸 640/768/1024）；生成按钮、带阶段文案/进度条/计时器的进度卡、错误条、本地推理说明。
- **右侧结果**：空状态有 4 步原理卡片；生成后：
  - 6 个阶段缩略图切换（原图 / 去背景主体 / AI 艺术稿 / 颜色感知二值化 / 连通与可剪性修复 / 最终成品；若去背景被跳过则 5 个）；每阶段配有解释性说明；点击主预览或「点击查看大图」打开全屏灯箱（Esc/点击关闭）。
  - 「成品指标」10 张卡：纸片连通、纸面留红、过细纸面（已修复 ✓ 及修前→修后）、实测线宽（P5/中位）、镂空数量、小镂空、自然搭桥、矢量 SVG、成品换算（cm→px/mm 与目标 mm）、总耗时（含 AI 生成）。
  - 处理提示（后端 warnings 与前端补充）；可折叠「查看本次提示词与生成参数」（实际提示词 + 刻法/艺术化/种子/步数/尺寸/去背景/强制连通 chips）。
  - 操作：**载入画布精修**（主按钮）、**导出 PNG**、**导出 SVG**、**对比传统模式**（切换到旧灰度阈值 155 的结果与说明，再点回 AI 成品）。
- **载入画布精修**：使用 `maskPng`（黑纸白底）调用 `loadPic(result.maskPng, cb)`（统一签名自动识别第二参为回调，并将 `finishCfg` 清空），与现有画布完全同构（1024、灰度底图、阈值 155、无反转），回调里把 `color` 设为所选纸色并刷新色板/图层/历史；随后关闭对话框并 toast「AI 剪纸（…）已载入画布 · 可撤销或继续精修」。此后可使用原有选区、镂空、连接、刀法、纹样、对称、拉形、图层、撤销/重做、存工程、导出等全部工具。`past` 历史在载入前已保存「载入图片」快照，撤销可回到载入前作品，重做恢复 AI 结果（实测 comps 205 → 1 → 205 → 1）；传统「从照片制作」/阈值调整照常工作。
- **导出**：PNG 下载 `纸上生花.png`（1024 抗锯齿成品，按所选纸色/背景；透明输出为 RGBA）；SVG 下载 `纸上生花.svg`（平滑样条、含背景 rect 或透明）。使用现有 `download()` 助手，重复点击会生成新对象 URL 并延迟回收。
- **CSP/资源**：仅使用现有 `data:`/`blob:` 图片与 `'self'` fetch；没有外部 CDN/字体/图片请求。

---

## 8. 启动、安装与复现

```bash
# 1) 运行（本 worktree 已构建好 run/JianChun；如修改 start.go 后重编）
cd /root/shared-nvme/PaperCutStudio/.agents/worktrees/integrated/run
CGO_ENABLED=0 GOCACHE=/tmp/gocache /usr/local/go/bin/go build -o JianChun start.go
mkdir -p /tmp/i2p_agent && (setsid ./JianChun > /tmp/i2p_agent/server.log 2>&1 < /dev/null & echo $! > /tmp/i2p_agent/server.pid)
grep -o 'http://127.0.0.1:[0-9]*' /tmp/i2p_agent/server.log | head -1   # 浏览器打开该地址
# 2) 新环境依赖（本机已装；torch/torchvision 若已有可跳过）
pip install --default-timeout 20 -i https://pypi.org/simple -r requirements-ai.txt
# 3) 可选：下载/校验 42 MB 分割权重（run/models 为本 worktree 的共享模型缓存）
python3 download-ai-assets.py            # 已就绪时直接校验；--check 仅检查
# 4) CLI 单图
python3 papercut_ai.py --input /path/photo.jpg --prompt "…" --out-dir /tmp/out --json-out /tmp/out/result.json --data-urls
# 5) UI 真实回归（需先启动服务；会真实调用 GPU 与 /generate）
python3 ai-ui/e2e_papercut_ui.py http://127.0.0.1:<port> /tmp/ui_out /path/photo.jpg
```

说明：`run/models`、`run/cuda`、`run/cpu` 是指向主 `run` 的符号链接（本地 exclude，不提交、不修改）。分割权重落在共享 `run/models/torch_cache/`（同样被忽略）；若换机器/清理了缓存，重新运行 `download-ai-assets.py` 即可；无该文件时仅「去除背景」自动降级。

测试/复现资源：真实样张及全部阶段图、SVG、指标 JSON 在 `/root/shared-nvme/PaperCutStudio/.agents/review/ai-img2papercut/`（不提交 git）：

- `board_before_after.jpg / .png`：6 类 before/after 对比板（原图 / AI 艺术稿 / 最终 / 传统阈值）。
- `<case>/{01_original,02_subject,03_ai_art,04_binary,05_topology,06_final}.png`、`init.png`、`final.svg`、`final_mask.png`、`compare_traditional.png`、`metrics.json`、`result.json`（含 dataURL；约 1–1.4 MB/个）、`_sheet.jpg`。
- `sources/`：外部测试原图（picsum.photos id 64/237/1031/1018/1025 等与仓库自带 `sample-photo.jpg`；仅本地 review，不入库不提交版权）。
- `ui/`：Playwright 截图（`01_baseline_new.png` → `13_text_generation_smoke.png`）、`ui_report.json`、实际下载的 `纸上生花.png`、`纸上生花.svg`（最后两轮已覆盖为最终版；**注意**：随后对 ai.js 仅做了一处指标副标题文字缩短（去掉「修前/修后」），不改变布局/交互/数值；`ui/` 中截图是改动前一轮，功能等价）。
- `variants/`：`ink_transparent`（墨黑纸+透明背景+30cm/1.0mm/2.5mm）、`no_force`（关闭强制连通）、`dog_strength084_fallback`（低 strength 暗度降级）、`arch_prompt_mountains`（旧提示词「山形屋顶」诱导出额外山峦的提示词敏感案例）。

---

## 9. 测试环境

- 单卡 NVIDIA RTX 3090 24 GB（测试时空闲），96 核 CPU，503 GB RAM；`/root/shared-nvme` 30 GB 可用，`/tmp` 28 GB 可用。
- Linux，Python 3.10.6；torch 2.1.0a0+cu121、torchvision 0.16、numpy 1.22.2、scipy 1.11、opencv 4.7、Pillow 9.2、networkx 2.6.3、einops、vtracer 1.0.0；Playwright 1.66.1 + Chromium headless。
- 生成参数：默认 `strength=0.90, steps=8, size=768`；最终工作分辨率 1024；默认 `size_cm=21, min_width_mm=0.6, min_hole_mm=1.5, bridge_strength=1.0`；未显式指定 seed（随机），各样本 seed 见 `result.json.params.seed`。

---

## 10. 测试结果

### 10.1 真实 GPU 样张（CLI，每类独立一次运行，最终代码）

| 类型 | 刻法（智能自动） | 去背景 | 纸片 前→后 | 桥数 / 总长 px | 纸面占比 | 过细占比 前→后 | 镂空 前→后 | 小镂空 前→后 | 实测线宽 P5 / 中位 mm | SVG 复合路径 / KB | 生成 / 总耗时 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 花卉 · 鸡蛋花（`flower`） | 阴阳结合 | 降级保留原图（覆盖 13%） | 4→1 | 3 / 76 | 32.1% | 0.15%→0.00% | 40→33 | 7→0 | 0.57 / 2.05 | 1 / 59.0 | 9.5 / 15.4 |
| 动物 · 黑色小狗（`dog`） | 阴刻 | ✓ 主体 58% | 3→1 | 2 / 21 | 36.3% | 0.04%→0.00% | 74→53 | 21→0 | 0.82 / 6.15 | 1 / 33.7 | 9.2 / 16.6 |
| 人物 · 持花女子（`person`） | 阴阳结合 | ✓ 主体 38% | 7→1 | 5 / 112 | 35.4% | 0.01%→0.00% | 135→108 | 27→0 | 1.64 / 3.77 | 1 / 50.2 | 9.4 / 15.6 |
| 建筑 · 水城运河（`architecture`） | 阴阳结合 | 降级保留原图（覆盖 9%） | 24→1 | 12 / 179 | 46.3% | 0.14%→0.00% | 397→153 | 245→0 | 0.82 / 3.28 | 1 / 80.2 | 9.5 / 15.5 |
| 风景 · 山谷公路（`landscape`） | 阴刻 | 降级保留原图（覆盖 0.4%） | 35→1 | 17 / 374 | 42.6% | 0.07%→0.00% | 89→56 | 33→0 | 0.82 / 4.92 | 1 / 75.9 | 9.4 / 15.4 |
| 动物 · 巴哥犬（`bird_yang`，阳刻/不去背景） | 阳刻（手动） | 关闭 | 7→1 | 3 / 50 | 40.9% | 0.02%→0.00% | 150→109 | 41→0 | 1.80 / 3.85 | 1 / 63.5 | 10.1 / 13.6 |

补充：各样本桥宽设计值约 3.8–10.9 px（对应 21 cm 下约 0.78–2.2 mm，均 ≥0.6 mm 最小线宽）；局部加粗新增像素 87–801 px；被删噪点/远小岛 0–17 个。后端分段耗时（ms）：分割 2786–3968（首次导入 torchvision 约 4 s，之后约 0.8 s；CLI 单次每请求重付导入）、生成 9250–10050、二值化 152–169、拓扑搭桥 241–599、可剪性修复 115–257、矢量化 137–262；单次端到端 13.6–16.6 s，其中 GPU 生成约 9.2–10.1 s。

**视觉复核（逐张亲看 `_sheet.jpg` 与最终 1024 PNG）**：

- **花**：原图粉白花簇与蓝天的配色被重绘为纯红剪纸，8 瓣放射花朵 + 卷云花边与侧边花叶；细密锯齿花蕊、月牙留白、对称团花；4 片（花体/左右云纹小件等）经 3 条短桥接到一体；最终 33 个镂空清晰。是六张里最像「可直接装框的传统团花」的一张。
- **小狗**：去背景 cutout（原图黑狗趴在白底，带轻微木纹残留）→ 模型生成端坐、耷拉双耳、大眼的黑色幼犬剪纸，身上月牙纹、脚边留白花边与底部栅栏纹样；阴刻块面饱满，版画感强。纸片 3→1（脚/底边等短桥 21 px）。**相似度局限**：保留了「黑色幼犬、垂耳、大眼、憨态」的语义与特征，但姿态从俯拍趴卧变成端坐、体型更卡通；不能当作照片级身份保持。
- **人物**：去背景完整保留墨镜、长发、白花与肩部；AI 输出圆形团花构图——戴墨镜的短发女孩捧一束小花，周围鱼鳞格、卷云、水滴、月牙与叶纹；阴阳结合、刀口利落，识别度高。原始二值有 7 片（花心若干小点、头饰等），5 条桥（共 112 px）将其连成一片，并删掉 1 个 27 px 远噪点；最终 108 个镂空。**局限**：人物脸型/发型/衣领被风格化重绘（墨镜+花束+微笑保留，但不保证像本人）。
- **建筑（水城运河）**：原始照片是彩色阶梯山墙老屋、运河、倒影与两条船。旧提示词「彩色山形屋顶老建筑」被模型按字面理解成山峦（见 §10.4 提示词敏感），修改为「水城运河边一排彩色尖顶老建筑与停泊的小船，倒映在水中」后输出更忠实的水乡剪纸：山墙屋列、桥、倒影水纹、乌篷船、角落鱼鳞花与月牙云纹；最终 153 个镂空，12 条桥（179 px）连接屋顶/月亮/水纹等 24→1 片，11 个远小岛（约 58–251 px）被清掉，245 个小镂空填平（水纹点、屋面小格）→ 保留主体大形，局部细节趋于干净块面。
- **风景（山谷公路）**：原图绿色峡谷、蜿蜒公路与阴云；AI 重绘为带方框边饰的山水剪纸：山峰、盘山公路、松树、云纹与一位戴帽背包的旅人（AI 自行添加，原图没有），风景被框成窗花/山水画幅；最终 56 孔、17 桥共 374 px（多为边框/山石/云纹之间的短接），删除 17 个远小点，整体像完整剪纸画。**局限**：添加了原图没有的人物，属于生成式再创作；若需严格不加元素应关闭或弱化生成（如提高原图约束、降低 strength，但过低会触发 §10.4 剪影降级），或明确在提示词写「不添加人物」。
- **巴哥犬（阳刻，不去背景）**：原图裹格子毛毯的巴哥犬坐在林间小径；直接原图作 init（无 cutout），AI 输出方框团花：裹格纹毯的巴哥犬居中，周围月牙、卷云、竹叶/藤蔓与水滴纹；黑白二值化去掉纸纹/投影，毯子格纹自然成为镂空；最终 109 孔、3 条短桥接上边框/卷云，形神兼备，阳刻线条清晰。作为「关去背景 + 阳刻 + 高纹样」组合验证通过。

### 10.2 传统模式对比（同一批原图）

旧灰度阈值（`gray < 155`）的结果见对比板第 ④ 列：花/狗/风景/巴哥暗部直接糊成实心红块（狗几乎成整块剪影、巴哥成白块红底噪点），建筑/人物碎成大量不连通的明暗淡斑；UI 实测人物照片走传统导入得到 **1474 片**（ink 454,855 px），阈值从 155 调到 120 后 ink 变为 290,210 px 但断片/噪点问题依旧。AI 路径不需要用户反复调阈值，交付即可剪的一片连续纸面——这正是「基于深度学习的图生剪纸优化」的价值。

### 10.3 Playwright 真实 UI 端到端（最终版 `ui/ui_report.json`）

环境：Chromium headless，1600×1000，locale zh-CN；从 worktree 的 `run/JianChun` 启动 `http://127.0.0.1:37127`，真实上传 `/tmp/i2p_agent/imgs/person.jpg`（768×768，0.05 MB），补充描述「戴墨镜的年轻女子，肩前捧着一束白色小花，面带微笑」，纹样细节调到 68%（验证滑块绑定输出 `68%`），其余默认。

| 检查项 | 结果 |
|---|---|
| 页面打开 & 入口 | 标题「纸上生花 · 交互式剪纸设计」；`#aiEntry` 可见于 header（x≈811,y≈16,201×40）；左栏卡片在「从照片制作」上方；与原布局无重叠，初始 `components(mask)=205` |
| 对话框 | 打开后 1280×917.25（body 1280×840）；`scrollWidth=1600=innerWidth` 无横向溢出；生成按钮完整可见在视口内 |
| 上传 | `#aiUpPrev` 显示 person.jpg 0.05 MB · 768×768 px；点击生成后错误条隐藏 |
| 生成进度 | 2.6 s 截图显示进度卡可见：「Z-Image-Turbo 正在艺术化生成剪纸（约 9–11 秒）…」、计时 3.2 s、按钮变为「AI 正在生成，请稍候…」并 disabled |
| 结果返回 | `POST /papercut` HTTP 200；后端 15.7 s（AI 生成 9.8 s），UI 总等待 17.9 s；6 个阶段 dataURL 全部解码显示；tabs = original/subject/art/binary/topology/final，默认 final 激活 |
| 指标（本次随机结果） | 纸片 4→1「连成一片」；纸面留红 36.6%（二值化 36.2%）；过细「已修复 ✓」0.01%→0.00%；实测线宽 1.64 mm（中位 3.77）；镂空 119（修前 176）；小镂空 57→0（填 58）；自然搭桥 2 条（清理孤岛 1）；SVG 56.1 KB / 1 路径 · VTracer；成品 21 cm · 4.88 px/mm，线宽≥0.6 mm · 镂空≥1.5 mm；总耗时 15.7 s（AI 9.8 s）——卡片无截断 |
| 阶段切换/灯箱 | 点「AI 艺术稿」tab 激活 art 并显示解释；点主预览灯箱打开（截图 09），点击关闭成功 |
| 对比传统模式 | 点击后按钮变「返回 AI 成品」、tab 取消激活、展示旧阈值图与说明；再点恢复 final 激活 |
| 导出 PNG | 浏览器真实下载 `纸上生花.png`，89,011 B；解码 1024×1024 RGB/Png（通过） |
| 导出 SVG | 真实下载 `纸上生花.svg`，57,479 B，合法 XML，VTracer 复合路径 1，含纸色/背景 |
| 载入画布精修 | 对话框关闭；`components(mask)=1`，ink 383,924 px，`color=#c9271c`，`layers=1`，`latest=载入图片`，`undoDisabled=false`，`status=编辑中`，notice 显示「AI 剪纸（阴阳结合）已载入画布 · 可撤销或继续精修」；截图 10 |
| 撤销 / 重做 | 撤销后恢复到初始双鱼：`components=205`、ink 385,122、latest 初始作品、undoDisabled=true、redoDisabled=false；重做后回到 AI 结果：`components=1`、ink 383,924、latest 载入图片 |
| 旧「从照片制作」 | 通过隐藏 `#file` 上传 `arch2.jpg`，`components=1474`、ink 454,855、latest 载入图片；把阈值改为 120 触发 change 后 ink=290,210、undo 可用（传统逻辑未回归） |
| 旧 AI 自由生成 | 点「恢复双鱼示例」→ 选 512/8 步/GPU/seed 42，填「月下玉兔与桂花，流云穿过圆月」点生成：`POST /generate` HTTP 200，6.37 s 后 msg=「生成完成 · 种子 42」，variants=1 并加载到画布，`components=1`、ink=311,245（文本生成未回归） |
| JS 报错 | `pageerror` 0 条、`console.error` 0 条（全程） |

截图见 `ui/01_baseline_new.png`（新入口与原界面）、`02_dialog_empty.png`（空状态）、`03_uploaded.png`、`04_generating.png`、`05_result_final.png`、`06_result_art_stage.png`、`07_result_binary_stage.png`、`08_result_traditional_compare.png`、`09_lightbox.png`、`10_loaded_canvas.png`、`11_after_undo.png`、`12_traditional_import.png`、`13_text_generation_smoke.png`。

> 说明：最后一次 e2e 运行中指标副标题显示「0.01% → 0.00%」（已无截断）；随后为让副标题更紧凑仅把「修前/修后」文字删除。`ui/` 中截图来自该最终运行，`ui_report.json` 记录数值一致（随机种子每轮不同，纸片/桥数等会小幅变化：UI 多轮实测 3→1、4→1、7→1 均收敛到 1）。

### 10.4 变体与鲁棒性测试

1. **关闭强制连通**（`variants/no_force`）：对建筑 AI 稿加 `--no-force-connected`，37 片仅清掉 5 个极小噪点后保留 32 片，`bridges=0`、无桥像素；warnings 明确「当前仍有 32 片纸面未连通（未启用强制连通），可在画布中用「连接」笔继续修补」。说明自动搭桥不是偷偷删片：大孤岛只连不删。
2. **墨黑纸 + 透明背景 + 30 cm / 1.0 mm 线宽 / 2.5 mm 镂空 + 阳刻提示**（`variants/ink_transparent`，复用花 AI 稿）：`px_per_mm=3.413`、`min_width_px=3.41` → r=2 → 加粗 2,221 px（纸面 21.933%→22.145%），过细 0.505%→0；最小孔 1 个（1 px²）被填；最终 PNG 为 **RGBA（alpha 0–255）**、SVG 无背景 `<rect>`、填充色 #262321；阳刻/高细节提示词正确生成（该测试未重新出图）。说明纸色/背景/物理参数链路完整，透明输出与矢量颜色正确。
3. **低艺术化程度的自动降级**（`variants/dog_strength084_fallback`，对同一小狗图 `--strength 0.84` 的 AI 稿复用后处理）：模型只给黑色幼犬加了红色轮廓与少量内部纹样，a* 红度仅覆盖 4.9%；自动改用暗度法，覆盖率 38.0%，得到完整幼犬剪影（含少数月牙纹镂空），1 片、过细 0、32 孔→8 孔（填 24 小孔）；warnings 提示提高艺术化程度到 0.90。若不做降级，原红度法只剩 4.9% 的红色描边、33 片碎线，完全不可用。这验证了二值化的自适应与用户提示。
4. **提示词敏感度**（`variants/arch_prompt_mountains`）：同一建筑照片用「水城运河边的彩色山形屋顶老建筑与停泊的小船」时，模型额外生成三座锯齿山峦与松树/弯月图案（仍是一幅不错的红色团花，但原图没有山）；将「山形屋顶」改为「一排彩色尖顶老建筑」后山峦消失，回归运河屋列/倒影/小船（最终 `architecture` 样本）。说明：补充描述与内置刻法词会影响生成内容，详见 §11.2；UI 默认不预填描述，由模型结合图像自行理解。
5. **SVG 栅格回检**：透明背景花 SVG 在 Chromium 1024 viewport 截图后，与最终二值 mask 的 IoU=0.9733、连通域数 1 vs 1；详见 §4.7。

---

## 11. 已知局限与第三阶段路线

### 11.1 已观察到的局限（如实列出）

1. **生成式重绘 ≠ 身份保持**：strength 0.90 时 Z-Image-Turbo 会把人物/动物重绘成更卡通、更对称的剪纸形象。人物保留了墨镜/长发/捧花/圆团花语义但不像本人；小狗保留了黑色幼犬、垂耳、大眼但姿态从趴卧变端坐；风景被添加了旅人。适合做「剪纸艺术化再创作」，若要求「必须同一只宠物/同一个人」，需要更强结构控制（ControlNet/InstantID/参考图）或更低 strength 并配合更强保留提示（但过低 strength 会让模型不重绘，触发剪影降级）。
2. **提示词敏感/可能脑补**：模型有时按字面添加山、人物、云纹等原图不存在的元素；对建筑这种「场景」照片，主体分割基本不可用（DeepLab 只认识局部物体），自动降级保留原图路线是正确行为，但因此建筑/风景的 img2img 初始图仍是原照片，构图约束弱于 cutout 场景。可在 UI 补充描述中明确「不要添加人物/建筑保持……」降低概率，但不是硬保证。
3. **低 strength 的失效与降级**：0.84 时模型可能只描红边；自动暗度降级挽救为剪影（细节少、几乎实心），所以 UI 默认 0.90，建议 0.88–0.94；0.92 亦可。低于 0.80 不推荐用于生成式剪纸（只适合当快速轮廓模式）。
4. **可剪性修复的取舍**：局部加粗会把尖锐三角/发丝刺变圆变粗（离散像素导致实际最小宽度 `2r+1` 可能高于目标，例 30 cm/1.0 mm → ~1.46 mm）；小镂空按内切圆直径填充会抹掉细碎蕾丝孔与细长缝（建筑样本 245 个小孔被填，水纹/格子细节变少）。用户可通过调小 min_hole_mm / min_width_mm 或关闭强制连通后在画布中手工恢复部分细节。
5. **「实测线宽 P5」与硬判据的差异**：ridge_p5_mm 是距离变换脊线近似，会统计到圆头/尖端等局部细点，个别样本（花 0.57 mm、狗 0.82 mm）可能显示低于目标 0.6–0.8 mm 边缘；硬判据是开运算 `thin_ratio_after = 0`。若需要「任意位置最小宽度 ≥ X mm」的严格保证，应改用中轴骨架 + 半径下界优化或形态学腐蚀+重建（第三阶段）。
6. **单一候选**：每请求固定一个随机种子只出一个方案；`smart` 只按旧阈值暗部占比做轻量启发式，不是 VLM 语义理解；没有 DINO/CLIP 自动评分选优。多次点击换随机种子可得到不同构图（本轮 UI 多轮结果从鱼鳞团花到花束团花不一，质量都在可用范围）。
7. **去背景模型能力边界**：DeepLabV3-MobileNetV3 是语义分割 VOC/COCO 21 类，对花卉特写/建筑/风景等「非物体」覆盖不足，被覆盖率阈值拒绝（诚实降级）；对黑毛衣（person2 若测）可能把人+衣服整体框入；没有发丝级 matting；建议后续换 BiRefNet / SAM2。
8. **引导线桥接未启用**：`_GuideRouter` 已实现但默认 `guide=None`；桥形为局部厚度驱动的自然弓形，在极端跨越（如风景 374 px / 17 条桥）时仍可能跨过视觉上应绕开的位置；人工可在画布中重画/增删桥。
9. **性能**：单次 13.6–17.9 s（GPU 生成占 9–10 s，分割 torchvision 首次导入 2.8–4 s）；1024 生成尺寸未在 GPU 上实测（代码支持，预计更慢/更占显存）；每请求重新加载 Python/PyTorch（分割部分约 3–4 s），可用常驻 worker 降到 ~12 s。
10. **输出分辨率固定 1024×1024**，mm 换算基于此栅格；非常巨大的成品（如 100 cm）时 1 px≈1 mm，0.2–0.6 mm 参数会因像素取整失真，应提高画布或按打印倍率理解。SVG 为 1024 viewBox 的矢量，可无损放大但细节精度仍源于 1024 栅格。

### 11.2 第三阶段路线（可选，不影响本轮闭环）

- **多候选 + 自动评分**：一次请求并行/顺序生成 2–4 个 seed/strength（或 mode）候选；用 DINOv2/CLIP 图像相似度（主体保持）+ 剪纸风格分类/美学分 + 连通性/过细/小孔/桥长综合分自动选优并在 UI 展示候选缩略图。
- **VLM 语义理解**：用本地 Qwen3-VL（或对现有 Qwen3-4B 加视觉塔）自动识别主体、数量、姿态并生成/校验提示词；检测「AI 添加了原图没有的人物/山」并降低其权重或重采样。
- **更强结构/身份控制**：在 Z-Image-Turbo 生态中接入 ControlNet（Canny/Depth/HED 的 GGUF/ONNX 版）或用 IP-Adapter/参考图约束；如换 SDXL/Flux，则需配套剪纸 LoRA 与更大磁盘/显存预算，并保持「失败自动回退 Z-Image」。
- **分割升级**：BiRefNet（HR/portrait）或 SAM2 自动 mask + 人工可选的 Rough mask 修正；发丝 matting；对场景图输出主体/背景/天空分区指导提示词。
- **自训剪纸 LoRA / 程序化纹样增强**：收集传统剪纸数据集微调 LoRA（或轻量 adapter）；在二值稿上按区域骨架程序化刻入月牙/锯齿/鱼鳞/云纹刀路（可控密度、避让主体五官），把「风格像」从提示词驱动升级为可控纹样合成。
- **可剪性严格优化**：中轴骨架 + 距离变换求每处局部宽度；对 < 目标宽度的骨架段做保形膨胀（只在法向加宽）而非整块圆盘膨胀；用整数规划/加权最短路径做「孤岛桥接 + 重要性保护」全局优化，引入桥长、新增像素、粗纸附着、自然度、避让五官/文字等多目标代价；对闭合曲线做一次拓扑保持的平滑后回检。
- **矢量化质量**：对 VTracer 结果做栅格回检（连通域/孔数/最小宽度）并自动调 corner/length/speckle 参数；输出分层 SVG（纸面、外轮廓、镂空、桥）与 DXF/PDF 供激光切割；合并非常接近的轮廓线避免细缝。
- **性能工程**：常驻 Python worker（预热 torch/DeepLab/VTracer），请求队列与进度事件（SSE/WebSocket 实时阶段进度，替代前端估算的 ticker），GPU 模型常驻省去 sd-cli 每次 ~1 s 加载。
- **引导桥接启用**：把原图 Canny/枝干/轮廓线做成引导代价图，配合 A* 路由 + 回检限幅，先离线评估再开启。

---

## 12. 变更文件与提交

- `run/papercut_ai.py`、`run/papercut_ai_lib/{__init__,prompts,segment,imaging,topology,vectorize}.py`：新增管线与库。
- `run/start.go`：新增 `/papercut` 处理、共享锁、参数校验、Python 调用、错误映射；`/generate` 保留；`LOCAL_TOKEN` 全部替换。
- `run/studio.html`：嵌入 AI 入口/卡片/对话框/样式与逻辑；`loadPic(src, cfg, cb)` 统一签名（成形配置 + 载入回调，兼容旧调用）。源文件在 `run/ai-ui/`，`apply_ui.py` 对整合版保持幂等（不覆盖成形/桥接代码）。
- `run/ai-ui/{ai.css,ai.html,ai.js,apply_ui.py,e2e_papercut_ui.py}`、`run/requirements-ai.txt`、`run/download-ai-assets.py`、`docs/papercut-ai.md`。
- 未提交（且不应提交）：`run/JianChun`（本地重建，git ignore）、`run/models/*`、`run/cuda`、`run/cpu`、review 产物、测试原图。提交信息：`feat: deep-learning image-to-papercut pipeline and UI`。


## 13. 整合后 UI 增补（演示版）

- 产品名已更新为 **纸上生花 · 交互式剪纸设计**；导出文件名为 `纸上生花.png/.svg/.jc`（AI 对话框为 `纸上生花-AI剪纸.png/.svg`）。
- 左栏“传统成形”增加独立 **外轮廓** 与 **对称折叠** 复选框（配置仍存于图层 `f:{shape,fold,border,sym}`）；右栏“造型”新增 **阴阳刻转换** 按钮（保留外轮廓内翻转纸/镂空，可自动重新连通，支持撤销/重做）。两者与 AI 图生剪纸互不冲突；详见 `docs/integration-report.md §7`。
