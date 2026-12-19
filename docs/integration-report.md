# 三分支整合报告（feature/integrated）

> 整合日期：2026-12-19（Asia/Shanghai）
> 集成分支：`feature/integrated`；worktree：`/root/shared-nvme/PaperCutStudio/.agents/worktrees/integrated`
> 共同基线：`pre-video-make` → `d62af09 fix: make Linux runtime work on mirrored GPUs (CUDA 86+89, real CPU mode)`

## 1. 原始分支分析

三个原始 worktree 在整合前均为 **0 未提交修改**，未被本整合修改、重置、清理或提交。

| 分支 | Worktree 路径 | 提交 | 相对基线改动 |
|---|---|---|---|
| `papercut-medallion` | `.agents/worktrees/papercut-medallion` | `7e40393 feat: traditional papercut silhouette and symmetry finishing` | 仅 `run/studio.html`（+292/−6） |
| `natural-bridging` | `.agents/worktrees/natural-bridging` | `3e8b6e8 feat: organic connectivity bridges and auto-connect on generation`；`e36fa66 improve: grayscale-guided, cost-aware organic bridges` | `run/studio.html`（+537/−19）、`run/使用说明.txt`（+1 行说明） |
| `ai-img2papercut` | `.agents/worktrees/ai-img2papercut` | `5bea59f feat: deep-learning image-to-papercut pipeline and UI` | 17 个文件：`run/studio.html`、`run/start.go`、`run/papercut_ai.py`、`run/papercut_ai_lib/*`、`run/ai-ui/*`、`run/download-ai-assets.py`、`run/requirements-ai.txt`、`docs/papercut-ai.md` |

三者是同一基线后的并行开发，没有彼此祖先关系；`natural-bridging` 的第二提交是对其第一提交的增强，不是独立分支。

### 1.1 各分支核心改进

- **papercut-medallion**：文生剪纸的“传统成形”。按构图改写 Prompt；`convert()` 中对圆形做 D_n 折剪对称 + 莲瓣/菱形/连珠圆边环，方形做 D4 四折对称 + 回纹角花方窗框，左右对称做竖直镜像 + 椭圆莲瓣边环；对称轨道径向纸桥确保成形后 1 片连通；新增折数下拉、手动重新成形/还原、图层 `f:{shape,fold}` 随工程/撤销保存。
- **natural-bridging**：浏览器端通用连通优化。`organicBridge()`（4 连通标注、Chamfer 距离变换、Voronoi 候选、Prim MST 综合代价、局部切线端点、变半径三次贝塞尔、3× 超采样合成）用于 0/1 mask；`convert()` 阈值化后按 `#autobridge`（默认开）自动执行；手动“自动补桥 · 自然曲线”复用同一算法；v3 接入底图灰度导引（MST 白度权重、薄笔触切线对齐奖励、长间隙 A* + 方向/弯折惩罚 + 自适应回退）。
- **ai-img2papercut**：基于深度学习的图生剪纸完整闭环。复用本地 Z-Image-Turbo img2img（768、8 步、strength≈0.90）生成剪纸风艺术稿；可选 DeepLabV3-MobileNetV3-Large（42 MB 权重）深度主体分割；CIELAB 红度+暗度 Otsu 颜色感知二值化；Python 拓扑/可剪性/矢量化（Prim MST+Voronoi 自然曲线桥、局部加粗、最小镂空填充、VTracer 平滑 SVG）；新增 Go `POST /papercut`、共享 GPU 锁、AI 对话框 UI、六阶段缩略图/指标/载入画布/导出。

## 2. 功能对比矩阵与整合策略

| 功能模块 | papercut-medallion | natural-bridging | ai-img2papercut | 推荐整合方案 |
|---|---|---|---|---|
| 文生剪纸 Prompt/构图 | 按圆/方/镜像/自由改写，要求对称重复与闭合外框 | 无 | 原通用 Prompt（仅 AI 图生模式另有提示词） | **采用 medallion `genPrompt`**，AI 图生剪纸使用自身 `papercut_ai_lib/prompts.py`，互不覆盖 |
| 文生剪纸对称/外轮廓/边环 | D_n/D4/镜像折叠 + 装饰边环 + 对称径向桥 | 无 | 无（其深度图生样张自带构图/外框由模型生成） | **采用 medallion**，仅作用于文生 AI 生成层与手动“重新成形”；照片导入、`#reset`、AI 深度成品不自动套用 |
| 文生/照片/画布编辑连通桥 | 成形内部 `finishBridge`（径向、保对称轨道） | `organicBridge` v3（灰度导引、综合代价、贝塞尔，通用） | Python `topology.py`（服务端 AI 图生管线，含距离场/骨架/可剪性） | **按处理域保留三套而非合并成一套**：medallion 成形后已 1 片，`organicBridge` 对单连通片 O(1) 快速返回；浏览器端文生/传统照片/手动编辑用 JS `organicBridge`；AI 深度学习服务端管线用 Python 拓扑（它还有物理线宽/镂空/矢量化上下文）。同一运行时内无重复桥接路径 |
| 自动连通开关/手动一键补桥 | 无（成形恒连通） | `#autobridge` 默认开；按钮改“自动补桥 · 自然曲线”，显示条数/片数/耗时/新增像素/灰度导引 | 无（AI 对话框自带“强制连通 · 自动搭桥”，桥强度进入 Python 管线） | **完整保留 natural-bridging 的 UI/逻辑**；AI 对话框的强制连通是独立管线选项，命名区分 |
| 图层/工程数据模型 | `f:{shape,fold}` 经 sync/snap/restore/activate；旧 `.jc` 兼容 | 不改变结构（直接保存连通后的 `m`） | 不改变结构；载入画布调用 loadPic | **保留 medallion `f` 字段**；统一 `loadPic(src,cfg,cb)` |
| 图生剪纸（深度学习） | 无 | 无 | 完整管线 + Go `/papercut` + 对话框 | **完整保留**，为新增核心模式 |
| 传统快速照片模式 | 保留原阈值流程（不自动成形） | 自动桥接会影响导入/调阈值后的片数 | 保留原流程并保留“对比传统模式” | 两者组合：阈值 → 可选成形 → 自动桥接；照片默认不自动成形，可手动“当前图层重新成形”；可在检测面板关闭自动连通回到原传统模式 |
| 主体分割/物理可剪性/VTracer SVG | 无 | 无 | DeepLabV3（可选）/距离变换/局部加粗/最小镂空/VTracer | 完整保留在 Python 管线 |
| 模型加载/资源 | 无新增 | 无新增 | 复用 Z-Image-Turbo；新增 42 MB 分割权重缓存；`vtracer==1.0.0`；Go 共享 GPU 锁 | 保留 AI 分支资源管理；模型权重/缓存均 ignored，不入 Git |
| 文档 | 无 | `使用说明.txt` 自动连通说明 | `docs/papercut-ai.md`、`requirements-ai.txt`、`download-ai-assets.py` | 合并文档并补整合状态；新增本整合报告 |

## 3. 最终架构

```
浏览器 run/studio.html
├─ 文本生成 AI 自由创作 ──► POST /generate ──► sd-cli Z-Image-Turbo (txt2img)
│        └─ 选方案载入 loadPic(blob, pendingFinish())
│              ├─ convert(): 阈值 → [medallion finishMask: 对称折叠+装饰边环+径向桥]
│              │             → [natural-bridging organicBridge(灰度导引)] → segment/showFinish
│              └─ 图层快照保存 finishCfg (f) + mask/base，支持撤销重做/工程复开/重新成形/还原
├─ 传统照片制作（快速/降级） ── 阈值 → 同上 convert()（默认不自动成形，自动桥接可关）
├─ 画布编辑/纹样/刀法/细线检测/自然补桥/PNG·SVG（原功能）
└─ AI 图生剪纸 · 深度学习（对话框，run/ai-ui 源片段内嵌）
         └─ POST /papercut ──► Go start.go（token/Origin、15MB 限制、共享 GPU 锁、240s 超时）
               └─ python3 run/papercut_ai.py
                    可选 DeepLabV3 主体分割 → 提示词 → sd-cli img2img（strength 等）
                    → CIELAB 红度/暗度 Otsu 二值化 → Python topology 孤岛/自然桥/可剪性
                    → VTracer SVG → JSON 返回六阶段图/指标
         └─ 结果：阶段切换/灯箱/指标/导出 PNG·SVG/对比传统/载入画布（loadPic(maskPng, cb)）
```

统一约定：
- 画布 mask 仍为 `Uint8Array(1024*1024)` 二值；`base` 仍为 0–255 灰度；`level/neg` 语义不变；`color` 仍为 `#rrggbb` 画布纸色。
- 图层可选 `f:{shape,fold}`；没有 `f` 的旧工程、照片层、AI 深度成品均按未成形打开。
- AI 深度模式与 `/generate` 共用同一把 GPU 锁，避免 24GB 3090 上两个 sd-cli 同时推理；模型由 sd-cli 每次进程加载（未引入重复常驻模型）。
- Python 依赖 `vtracer==1.0.0` 已安装；分割权重在 `run/models/torch_cache/deeplabv3_mobilenet_v3_large-fc3c493d.pth`（42 MB，ignored，可重新下载）。

## 4. 代码/逻辑冲突与语义解决

整合在新 worktree `.agents/worktrees/integrated` 的 `feature/integrated` 分支进行，按模块顺序提交（保留原始分支历史）：

1. `336091d merge: integrate natural-bridging (organic, grayscale-guided bridges)`：无冲突引入桥接与说明。
2. `0e0ff9d merge: integrate papercut-medallion (symmetry + border finishing)`：
   - `run/studio.html` 唯一冲突位于原 `convert()/loadPic()` 两行。**人工语义合并**为：
     - `convert()`：`if(!base)return` → 若 `finishCfg` 且非自由构图用 `finishMask`，否则灰度阈值 → 若 `#autobridge` 开则 `organicBridge(mask,{gray:base,level,neg})` → `segment(); showFinish()`。
     - `loadPic(src,cfg)`：载入底图后设置 `finishCfg=cfg?{shape,fold}:null`、清空 `finishStatus`，走合并后的 `convert()`。
   - 成形后已为 1 片（`finishBridge` 保对称），故自动桥接仅快速返回不改变画面；自由构图/还原未成形后仍受自动桥接保护。
3. `ca1b0ea merge: integrate ai-img2papercut (deep-learning image-to-papercut)`：
   - 自动合并新增的 Python/Go/文档/样式/脚本与左侧 AI 卡片。
   - 冲突 1（右栏 `p3` 检测面板与 AI 对话框 HTML 相邻）：保留 natural-bridging 的 `#autobridge` 与“自动补桥 · 自然曲线”按钮；把 AI 对话框/灯箱块按正确 DOM 顺序插回 `<div id=notice hidden>` 之前，未丢任何对话框元素。
   - 冲突 2（`convert()/loadPic()` vs ai 分支的 `loadPic(src,cb)`）：**丢弃两套被覆盖的旧实现**，采用统一 `loadPic(src,cfg,cb)`：当第二参是函数时视为完成回调（AI `#aiLoad` 调用方式），对象时视为成形配置（medallion 方式），无第二参时保持旧照片/示例调用；`convert()` 统一为上述成形+自动桥接管线。
   - 逻辑核对：AI `#aiLoad` 传入最终 `maskPng`（黑纸白底）→ 阈值恢复 1 片 mask → 回调设置纸色/色板/图层并提示；“`cb` 在 convert/buttons 之后执行”，与原先一致。AI 深度生成不受文生 Prompt/传统成形影响；自动桥接对 1 片 mask 无副作用。
   - `run/start.go` 保留 AI 分支全部 `/papercut` 实现与 `/generate`；`LOCAL_TOKEN` 全部替换（页面内两处令牌）；用 `go build` 重建 worktree `run/JianChun`（ignored）。
   - `run/ai-ui/apply_ui.py` 更新：识别整合后的 `loadPic(src,cfg,cb)`，避免误判/覆盖成形与桥接代码（在整合副本上重放仅增加空白，无功能改动）。
   - 文档：`docs/papercut-ai.md` 标注已整合、更新统一签名与启动路径；`run/使用说明.txt` 增补传统成形与 AI 图生剪纸说明；新增本报告。

### 4.1 舍弃/替代列表

- **未舍弃任何分支的有效功能**：三分支独有功能均保留或按其运行域合理并存。
- 舍弃的仅是**冲突中已被语义替代的旧实现片段**：基础 `convert()`、基础 `loadPic(src)`、`loadPic(src,cb)` 局部版本；以及 natural-bridging 已在文案/处理上替代的旧 BFS `自动补桥 · 5 px` 按钮文本与旧处理。它们都被统一函数取代，不是删功能。
- 保留三套桥接（medallion 对称径向桥、JS organicBridge、Python topology 桥）是**按职责分层**，不是重复实现：分别服务“对称成形内部结构连接”“浏览器交互式文生/照片/编辑”“服务端深度图生剪物理可剪性闭环”。
- 未合并 `app/studio.html`（旧基线）与 `video/`（展示片管线），其不属于本整合范围；主 checkout `pre-video-make` 未改。

## 5. 实际验证结果

测试环境：RTX 3090 24GB（CUDA 12.1，PyTorch 2.1.0a0+cu121），Python 3.10，Playwright 1.66.1 Chromium headless，1600×1000。

### 5.1 构建/静态检查
- `cd integrated/run && CGO_ENABLED=0 /usr/local/go/bin/go build -o JianChun.new start.go` 成功（7,632,725 B）；服务启动、`/`、`/generate`、`/papercut` 均正常。
- 抽取整合后 `run/studio.html` 两段脚本（主脚本 2,756,702 chars + AI 脚本 17,567 chars）`node --check` 通过；HTML 164 个 id 无重复；无冲突标记；`organicBridge/finishMask/convert/loadPic/sync/activate/showFinish` 各仅 1 个定义；`finishCfg/lastBridge` 各 1 个声明。

### 5.2 集成版真实端到端（`/root/shared-nvme/PaperCutStudio/.agents/review/integrated/e2e_integrated_report.json`，全程 `errors=[]`）

| 场景 | 结果 |
|---|---|
| 初始页面（双鱼示例，自动连通默认开） | 1 片，ink 388,715，`finishCfg=null`（未成形），无报错 |
| **AI 图生剪纸** 上传 person.jpg + 真实 GPU 生成 | 18.03 s UI 等待；6 阶段 tab 正常；指标：纸片 8→1、纸面 37.0%、过细 0.02%→0、实测线宽 2.05 mm、镂空 90、小镂空 94→0、自然搭桥 6 条、SVG 57.2KB/1 路径、总耗时 15.5 s（AI 9.2 s）；无 warning；导出 `ai_纸上生花.png` 91,670 B（1024² RGB）、`ai_纸上生花.svg` 58,603 B（XML 合法，1024 viewBox，1 path） |
| AI 成品“载入画布精修” | 对话框关闭，`mask` 1 片 ink 388,208（≈37.0%），`finishCfg=null`；**撤销**回初始双鱼 ink 385,122 / 1 片（新默认自动桥接连通版），**重做**回 388,208 / 1 片 |
| **文生剪纸 + 传统成形 + 自动桥接**：圆形团花，玉兔，512/8，seed 202 | 真实 GPU 7.7s；`finishCfg={shape:'circle',fold:0}`；状态“圆形团花 · D8 折剪对称 · 莲瓣连珠圆环 · 473 ms”；1 片，ink 543,511；导出的最终 mask：对称 IoU v=0.683 / r180=1.000 / bestRot4=0.999，外环覆盖 100%（成形前基线 v=0.484/r180=0.432） |
| 成形“还原未成形”+ 自动桥接 | `finishCfg=null`，1 片，ink 337,752（原始阈值 mask 经灰度导引 organicBridge 连通）；撤销回成形 ink 543,511，重做回 337,752；再点“当前图层重新成形”回 543,511，状态 D8 400 ms；`#check` 报告“共 1 片” |
| 方形窗花：喜鹊，512/8，seed 303 | 7s 级生成；`finishCfg={shape:'square',fold:0}`；1 片，ink 564,296；状态 D4 回纹角花方窗框 363 ms；导出 mask vSym=0.992/hSym=0.992/r180=0.999 |
| 关闭自动桥接后手动补桥（双鱼） | raw 205 片 ink 385,122 → 点自然曲线补桥 1 片 ink 388,715，提示“204 条曲线 · 205→1 片 · 260 ms · 新增 3593 像素 · 灰度导引 0 条”；撤销 205 片、重做 1 片 |
| 传统照片导入（arch2.jpg） | 自动桥接开启时 1474 原始片 → 3 片（ink 484,915），`lastBridge before=1474 after=3`；阈值 155→120 后自动 1 片 ink 340,676；无报错。**A/B 对照 natural-bridging 原分支单独运行同一图结果完全一致（before=1474/after=3/bridges=1473/length=8541.98/added=30060/guided=true/routed=6）**，属既有算法在极复杂二值图上的已知上限，非整合回归；可在检测面板继续手动画连接或调阈值 |
| 灰度导引桥接（注入淡灰草稿线测试图 `faintline_modelorig.png` 传统导入，自动连通开） | 18→1 片，`lastBridge.guided=true, routed=1, bridges=17, added=1725 px, ms=354.6`，无报错；证明 natural-bridging v3 灰度导引/寻路在集成版仍生效 |
| 旧功能回归 | AI 分支原有 `e2e_papercut_ui.py` 流程（传统导入/阈值/文本生成）在集成后由本脚本覆盖；主分支 `papercut-medallion`/`natural-bridging` 原有独立测试报告保留在各自 `.agents/review/`，本整合版关键能力逐一复测通过 |

### 5.3 保留的未验证/既有局限（如实说明）
- **Windows/Vulkan 路径未在本实例验证**（当前为 Linux + CUDA + RTX 3090）；`run/使用说明.txt` 中 Windows 离线包描述保留原文，AI 深度学习模式需要 Python 依赖，文档已注明。CPU 强制模式已在基线 fix 时直接验证 `--backend cpu` 生效，但未在本次整合后重跑完整 CPU 生成（耗时数分钟，非本次改动）。
- **AI 深度图生模式**仍为单候选，无 DINO/CLIP/VLM 自动评分，未自训剪纸 LoRA，未启用 Python `_GuideRouter`（默认 `guide=None`）；1024 生成尺寸未在 GPU 实测，默认 768；strength 0.90 属于重风格化，人物/动物身份不严格保持。详见 `docs/papercut-ai.md §11`。
- **传统照片复杂阈值**自动桥接可能残留个位数/极少数小岛（arch2 样例 3 片），属 natural-bridging 既有行为；可手动关闭自动连通、调阈值或继续用连接笔。
- 文生圆形团花对“单个居中主体”可能被折成严格对称纹样导致原主体不再可辨（medallion 既有取舍，可改选左右对称/还原未成形/自由构图）。
- 本次未在真实物理切割机上验证最小线宽/镂空；可剪性指标为像素级距离变换近似（AI 分支既有局限）。
- 三个原始分支及主 checkout 未变：`papercut-medallion` `7e40393`、`natural-bridging` `e36fa66`、`ai-img2papercut` `5bea59f`、`pre-video-make` `d62af09`。

## 6. 最终交付与启动

- **集成分支**：`feature/integrated`
- **整合 Worktree**：`/root/shared-nvme/PaperCutStudio/.agents/worktrees/integrated`
- **启动**：
  ```bash
  cd /root/shared-nvme/PaperCutStudio/.agents/worktrees/integrated/run
  ./JianChun          # 打开终端打印的 http://127.0.0.1:<port>
  ```
- **依赖/模型**：Python 全局已装 `vtracer==1.0.0`（以及既有 torch/torchvision/opencv/scipy/numpy/Pillow）；分割权重已缓存在共享 `run/models/torch_cache/`（ignored）；`run/cuda`、`run/models`、`run/cpu` 为本 worktree 的 ignored 运行时 symlink；`run/JianChun` 已按整合版 `run/start.go` 重新构建（ignored）。`run/models.json` 仍只列原有三个生成模型；分割权重下载校验用 `run/download-ai-assets.py`。
- **复现测试**：`python3 /root/shared-nvme/PaperCutStudio/.agents/review/integrated/e2e_integrated.py <url> <out_dir> /root/shared-nvme/PaperCutStudio/.agents/review/ai-img2papercut/sources`；测试产物在 `.agents/review/integrated/`（不提交 Git）。
- 清理：测试服务已停止；未 push；未删除任何原始 worktree/分支；未提交模型/缓存/临时文件。


## 7. 展示版后续更新（2026-12-19 下午）

- 应用更名为 **纸上生花 · 交互式剪纸设计**（`f77331c`）：标题、页眉、导出文件名同步更新；旧 `app/studio.html` 仅为历史基线未改。
- 传统成形面板拆出独立 **外轮廓** 与 **对称折叠** 选项（`finishCfg` 增 `border/sym`，旧工程缺省为 true），支持无外框对称、不对称主体+外框、都关闭保留原剪影；`finishCircle/Square/Mirror` 外框可选，去外框时用 `organicBridge` 自动保连通。
- 造型面板新增 **阴阳刻转换**：从边界洪泛求外轮廓（填充孔洞后的剪影），在外轮廓内翻转纸/镂空；开启自动连通时调用 `organicBridge` 保持单片，可撤销。
- 重新录制 4 分钟演示片：`video/纸上生花-交互式剪纸设计演示.mp4`（详见 `video/README.md`、`video/分镜脚本.md`），覆盖文生图多种子选优、图生图、外轮廓/对称开关、魔棒、拉形、局部变换、纹样替换、纸色、多图层、撤销重做、自动桥接、阴阳刻转换、布景预览、PNG/SVG/JC 导出等。

## 8. 第二轮修订（用户视觉反馈整改，2026-12-19 晚）

- **空白初始画布 + UI 精简**（`94b6adb`）：移除 2.7 MB 内嵌双鱼示例，默认空白 1024 画布；清空画布按钮替代恢复示例；删除大量说明文字；默认构图“自由构图”，AI 自动成形/外轮廓/对称折叠全部不勾选；AI 图生结果只保留最终成品与载入/导出，隐藏阶段缩略图/指标面板。
- **文生图文字对应度**：自由构图富场景使用与独立实验一致的富剪纸 prompt 模板（传统/北方风格）或简洁大块面模板（现代极简风格），复现审核通过的 `A_nianhua_s1101`（传统民俗）与现代极简同种子结果；四个种子一次生成、画布/左栏可见四方案，支持选优。
- **高折数保语义折剪**（`67ee14d`，专题 agent `semantic-folds`/MiniMax-M4）：默认“保语义折剪 · 主景 + 折边”——中央主景 r≤0.8 内环半径保留原构图，外圈按 6/8/10/12 折复制成 n 角星形边饰、n 条辐条、n 个波浪内环，外环莲瓣 12/16/20/24 枚；方形窗花保留主景 + 四角方窗/回纹边；取样环带回退、软阈值补采样。旧“全幅折叠 · 纯纹样”保留为下拉选项且输出不变。`finishCfg.keep` 兼容旧工程，单次成形 0.32–0.60 s。证据 `.agents/review/round2/semantic_folds/report.md`、`before_after_6_8_12.jpg`、`final_sheet.jpg`。
- **图生剪纸返修**：独立审核 Gate1 否决旧狗（木地板底座乱码）与旧运河（船体含混/水纹碎乱），同源同种子返修：狗 `seed=878699554`、refined extra_prompt 去掉木地板/背景（默认智能→阴刻、强度0.90、纹样62%、去背景）；运河 `seed=2017210064`、refined desc、纹样55%、强度0.90（分割拒绝则原图 letterbox）。选 `ai_retry/dog_B_s878699554.png`、`ai_retry/canal_A_s2017210064_d55.png`，均已通过独立审核；JSON 留在 `.agents/review/round2/ai_retry/`。
- **交互素材**：审核选定 `test_style/B_maodie_jianjie_s1101.png`（真实生成花猫+蝴蝶+菊花、极简模板/seed1101），全部交互（魔棒/鱼鳞纹样/撤销重做/拉形/局部变换/纸色/多图层/自动桥接/阴阳刻/四布景/PNG+SVG+JC导出）均在该真实生成图上完成。
- **阴阳刻转换语义化**（`94b6adb`）：不再简单对整图取反（实心猫会只剩稀疏细线）；按纸面填充率在“阴刻块面 ↔ 阳刻线条”间切换：实心块面转边界线稿（侵蚀内边界带），线条稿在轮廓内填充成块面，视觉清晰且保持 1 片连通。
- **单曲配乐**：弃用两段切换，改用单曲 **Ripples**（Kevin MacLeod，独奏 Koto/古筝感、Calming/Relaxed，CC BY 4.0）；源尾部 5.0 s 静音先裁掉，再 atempo=0.835 保持音高铺至 240 s，1.5 s 淡入、4.5 s 淡出、响度归一化；成片 mean −21.8 dB / max −3.4 dB，片尾 234–239.4 s 仍有音乐并淡出。署名见 `video/assets/music/ATTRIBUTION.md`、片尾卡与视频 metadata。
- **最终视频**：`video/纸上生花-交互式剪纸设计演示.mp4`（1920×1080/30fps/H.264+AAC/240.00 s/65.5 MB），旧版底部全宽条改为旧式居中自适应深色圆角小胶囊（bottom 46px）；录制层隐藏本片从未操作的底部选区工具条与 App 自带底部 notice，避免遮叠；生成等待全部硬切；狗/运河结果图 1.42× zoom；控制关键步 zoom。卡片含片头/3章节/真实快照“成形效果对比”总结页/片尾。
- **独立审核**：新审核 agent `reviewer-m4`（MiniMax-M4）接手旧 reviewer 报告（`reviewer_gate1.md`、`reviewer_gate1b.md`）。Gate2 报告见 `reviewer_m4_gate2.md`（有条件通过，列 M1–M5）；Gate3 见 `reviewer_m4_gate3.md`（高折数语义、M1–M4 PASS，列 M6 片尾静音与 M5 工具条遮叠）；最终 Gate4 见 `reviewer_m4_gate4.md`。专项高折数 agent 报告 `semantic_folds/report.md`。
- 所有测试截图/抽帧/报告在 `/root/shared-nvme/PaperCutStudio/.agents/review/round2/`，未 push，未改其它 worktree/分支。

## 9. 新增：写实风格图生剪纸（FLUX.2 klein 4B，2026-12-19 晚）

同事提供 `JianChun-Edit.exe`（Windows 启动器）、`studio-edit.html`（参考图与文字创作前端）以及北大网盘 klein 文件夹的模型权重；本机为 Linux + RTX 3090，因此没有直接运行 Windows exe，而是把同一套参考图生成后端与交互流程接入 `纸上生花` 现有 Go 服务与 `run/studio.html`，复用现有 `stable-diffusion.cpp master-1248-c48ce01` 的 `sd-cli`（已内置 FLUX.2 klein 4B 参考图与重绘能力）。

### 9.1 模型权重（不提交 git，放在共享 `run/models/`）
来自北大网盘 `klein` 文件夹（`https://disk.pku.edu.cn/anyshare/m/zh-cn/link/AAFFF185DE0CFB4A6780814E3E16919851/...`，link id `AAFFF185DE0CFB4A6780814E3E16919851`，与同事 exe 内嵌 manifest 一致）；放入 `run/models/` 并已通过 SHA-256 校验：

| 文件 | 大小 | SHA-256 |
|---|---|---|
| `flux-2-klein-4b-Q4_0.gguf` | 2,460,378,560 B | `d1023499ef3f2f82ff7c50e6778495195c1b6cc34835741778868428111f9ff4` |
| `Qwen3-4B-Q4_K_M.gguf` | 2,497,281,312 B | `f6f851777709861056efcdad3af01da38b31223a3ba26e61a4f8bf3a2195813a` |
| `flux2-vae.safetensors` | 336,211,292 B | `868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3` |

新增 `run/klein-models.json`（清单/大小/SHA/来源 URL）与 `run/download-klein-assets.py`（`--check` 校验、默认从清单 URL 断点下载）。现有 Z-Image/DeepLab 模型未改动。

### 9.2 后端 `run/start.go`（`papercut-edit` 分支新增）
- `GET /installed` → `{"klein": true|false}`：检查三个权重文件存在、字节数精确匹配且 `cuda/sd-cli` 可用。
- `POST /realpaper`（同源 `X-Local` + `Origin` 校验，复用现有全局 GPU 锁，避免与 `/generate`、`/papercut` 并发抢卡）：
  - 请求 JSON：`{image: preparedRefDataURL, prompt, strength(0.30–1.00), steps(默认12, 1–16), size(512/640/768/1024), seed(-1随机), low}`；最大 28 MB body / 15 MB 原图；仅 JPEG/PNG/WebP。
  - 参考图与重绘：`sd-cli --diffusion-model models/flux-2-klein-4b-Q4_0.gguf --llm models/Qwen3-4B-Q4_K_M.gguf --vae models/flux2-vae.safetensors -r reference.png -i reference.png --strength S --cfg-scale 1.0 --sampling-method euler --steps N -W size -H size -s seed -p prompt -o realistic.png`；`low=true` 追加 `--offload-to-cpu --vae-tiling`（本机 RTX 3090 实测 512px 默认约 **4–5 s**：整机模型加载+4步推理，关/开低显存约 3–5 s）。
  - `-r` 提供 FLUX.2 参考潜变量，保留主体身份/构图；`-i + --strength` 提供真正的重绘强度档位：实测 0.60 更贴近原图写实红纸质感（猫呈工笔红纸质感、锦鲤呈层叠红白纸雕），提高到 0.75–0.90 会增加传统剪纸花边/镂空/桥等纹样并更风格化。两个参数缺一不可：仅 `-i` 会生成与参考无关的随机人物，仅 `-r` 时 strength 不生效。此结论来自 155.jpg/156.jpg 实测对照。
  - 成功返回 JSON：`{ok, image:"data:image/png;base64,...", seed, size, steps, strength, elapsed, engine:"flux-2-klein-4b", low}`；失败返回中文 `{ok:false,error}`，日志写 `run/real-latest.log`（ignored）。`run/JianChun` 已用新 `start.go` 重建（ignored build artifact；`run/build-runtime.sh` 可重建 Go 启动器）。

### 9.2.1 纸红颜色自动校准（2026-12-20）
用户反馈模型原始输出的红色偏粉/偏绛（实测 60% 橘猫强红均值 RGB≈211,37,57，B 过高；75% 北方猫强红≈180,9,33，偏暗绛），与编辑器默认纸红 `#c9271c`（RGB 201,39,28，HSV 3.8°/0.861/0.788）不一致。`/realpaper` 在返回 PNG 前增加纯 Go 标准库后处理 `alignPaperRedPNG`：
- 只对偏红的纸面像素（R−max(G,B)>8，平滑权重至 42）生效；白底、中性灰阴影、黑色眼鼻不着色；
- 将纸面色相统一到 #c9271c 的精确色相（hSector≈0.936），保留每个像素的明度变化（写实光影/纸纹仍在）；饱和度映射 S'=min(0.90, 0.38+0.62·S) 适度提升粉调高光；明度向目标 V 拉近 45% 并 ×0.97，使 75% 的暗绛块面也回到正红区间；
- 响应增加 `"colorAligned":"#c9271c"`，界面结果元信息注明“已对齐默认纸红 #c9271c”。
实测校准后强红均值：橘猫传统60%≈(202,47,36)、北方60%≈(199,45,35)、北方75%≈(184,31,21)、传统75%≈(180,32,22)、锦鲤60%≈(181,37,28)，色相与默认纸红一致；示例图（01/02/04/05/06）与对比页已用校准后的真实应用结果重新生成。

### 9.2.2 重绘强度上限扩展到 100% 与 4 步分档（2026-12-20）
按用户要求把界面滑杆与后端校验上限从 90% 扩到 100%（范围 30%–100%，步长 5%，默认 60%）。需注意 Klein 固定 4 步采样时 sd-cli 会按 strength 折算有效去噪步数/起点：0.60→有效 3 步；0.75/0.80/0.85/0.90/1.00 均落在同一有效档位（4 步、相同起点），因此实测 80% 与 100% 的输出逐像素一致（锦鲤传统风格两文件 MD5 相同）；0.60 与 0.75+ 明显不同。若需更细的强度区分需提高采样步数（Klein 蒸馏模型推荐仍为 4 步）。

### 9.2.3 更高采样步数实验与档位改进（2026-12-20）
按用户要求测试更高步数：用 CLI 对锦鲤/橘猫在 4/6/8/10/12 步、不同强度下做了 25+ 张对照（证据 `.agents/review/step_exp/` 的 `sheet.jpg`、`cat_sheet.jpg`、`aligned_sheet.jpg`、`s12_sheet.jpg`、`s8_70_sheet.jpg`）。
- 质量：4 步与 12 步均无崩坏；步数提高后细节更充分（锦鲤鳞片、花团、桥/山纹更清晰；橘猫毛发块面与花枝层次更丰富）。RTX3090 512px 实测：4 步约 4–5s；8 步约 5–5.6s；10 步约 5–6.5s；12 步约 5.2–6.5s。
- 有效去噪步数规律：`有效步数 = min(steps, floor(strength × steps) + 1)`；4 步时 75%–100% 都合并为 4 步（所以 80%=100% 同图）。步数提高到 12 后，**强度每 10% 一档（30/40/50/60/70/80/90/100%）恰好映射到有效步数 4/5/7/8/9/10/11/12 步，8 个档位互不重复**，100% 终于与 90% 有真实差异。
- 实现：后端 steps 默认 12、允许 1–16；前端高级参数新增“采样步数”下拉（4 步·快速 / 8 步·均衡 / 12 步·精细（推荐），默认 12）；重绘强度滑杆改 step=10（30–100% 共 8 档）；强度下方实时显示“当前档位 x% · 采样 N 步 → 有效去噪 k/N 步”；结果元信息按实际步数显示。
- 12 步官方输出示例（新文件 11–15）：锦鲤传统60%=写实红白纸雕质感，80%=半写实花瓣/鳞片层叠，100%=完整平面剪纸花团+石桥；橘猫北方80%=大块面粗犷红白毛发，传统100%=繁花细线团花。对比图 `写实图生剪纸-结果/16_12步档位对比.png`。旧 4 步结果文件 01–10 仍保留作档位对照。

### 9.2.4 默认重绘强度改为 100%（2026-12-20）
按用户要求，写实对话框的重绘强度默认值由 60% 调整为 **100%**（滑杆与初始提示均为 100%，后端 `/realpaper` 未显式传 strength 时也默认 1.00）。默认采样步数仍为 12 步，因此默认生成即有效去噪 12/12 步、默认使用当前所选剪纸风格（传统民俗 · 细腻繁花）完成强风格化输出；如需写实保留原图可手动调低（60%=8/12步，30%=4/12步）。

### 9.3 前端（`run/studio.html` + 可维护源 `run/real-ui/{real.css,real.html,real.js}`）
- 入口：顶部新增玫红按钮 `写实图生 · FLUX.2 klein`（`#realEntry`）；左栏新增“写实图生剪纸 · FLUX.2 klein”卡片按钮（`.realOpen`）；原“AI 图生剪纸 · 深度学习”按钮/对话框全部保留不动。
- 新对话框 `#realDialog` 沿用当前净化设计语言；左栏：
  - 真实上传/拖拽参考照片（JPEG/PNG/WebP，≤15 MB），即时预览适配后的 1024 画布；
  - 模型状态（`/installed`）：“模型已就位 · 约 5.3 GB”/未检测到完整权重；
  - 描述 textarea（默认“保留参考图主体的轮廓、姿态和位置，将内部细节改成简洁流畅的镂空纹样。”）；保留重点 4 项、剪纸风格 3 项（沿用同事 `studio-edit.html` 的英文提示词模板与中文风格标签）；
  - 参考图适配（完整保留·留白 / 铺满画幅·居中裁切）、重绘强度 30–100%（默认 60%，每 10% 一档）；
  - 低显存模式·CPU 辅助（默认开）、预转红白色调（同事前端同款亮度→红白映射）；
  - 高级参数：生成尺寸 512/640/768/1024（默认 512）、随机种子、生成方案 1/2/4 张（顺序生成，seed+k）。
- 右栏：空态；结果大图（保持写实红纸纹理/光影，不二值化、不只显示线稿）、2/4 张对比缩略图、参数/种子/用时信息；**载入画布继续编辑**（走现有 `loadPic` 阈值转换后可继续精修，已验证 ink≈200k 且无报错）、**导出 PNG**（真实下载 `纸上生花-写实剪纸-<seed>.png`）、点击大图 lightbox。
- 说明：同事参考页中的 U²-NetP 主体提取复选框未移植（其 ONNX 在 exe 内嵌 JS/模型，不在网盘权重内；本功能用“保留重点 + 参考图适配 + 低显存 + 预转红白”覆盖主要用法）；同事页面里的 Qwen Image Edit 2511 20B 也未安装（仅接入网盘提供的 FLUX.2 klein 4B 权重，共 5.29 GB）。

### 9.4 实测验收（本机 RTX 3090，512px，默认 60%，低显存开）
- 附件示例 `155.jpg`（橘猫）：4.4 s 生成写实红纸橘猫，姿态/耳尖/长毛/卷尾/前爪均与参考一致；0.75 时转为带梅花/石桥意象的风格化团形剪纸，说明强度档位有效。
- 附件示例 `156.jpg`（红白锦鲤）：4.6 s 生成红白纸雕锦鲤，保留鱼身 C 形姿态、鳞片分区、尾鳍张开及纸层阴影；0.75/0.90 时出现花朵/石桥/水纹的传统剪纸化版本。
- 2 张对比：约 8.3 s 得到两张不同种子结果、缩略图切换正常；真实下载 PNG（~387 KB）；载入画布后 dialog 关闭、ink 200,423、无 pageerror/console error；模型未就位时 `/installed` false 且界面正确提示。
- 未涉及/未验证：Qwen 20B、U²-NetP、Win 原生 exe 运行；1024px/低显存关闭的高负载边界仅做小规模验证建议；其它机器需按 `run/klein-models.json` 安装权重（或运行下载器）。

## 10. 部分采纳同事 t2i“轮廓效果”（原生团花可选模式，2026-12-20）

- 依据：`t2i方案实验评估报告.md` 与独立审核员 `reviewer-t2i`（MiniMax-M4，`.agents/review/t2i_eval/reviewer_report.md`）结论 **B 部分采纳、以现有保语义折剪为默认**。完整实验图/指标在 `.agents/review/t2i_eval/`。
- 前端 `run/studio.html` 的「AI 自由创作」新增 `#t2iMode` 创作方式：默认 `free`（自由富场景 + 保语义折剪，原流程与提示词完全不变）；可选 `native`「原生团花 · 模型手绘花边（可选）」。切换原生时隐藏我们的构图/外轮廓/折数等手动成形控件，显示同事方案的结构化控件；切回自由恢复原自由描述与控件。原生生成结果 `loadPic(..., null)` 载入，避免误触发自由模式的自动成形。
- 原生模式：六段式团花提示词（`t2iNativePrompt`，与同事 `t2iPrompt` 同模板/同默认文本）；4 种外圈（莲花/牡丹梅花/菊花/回纹）；5 种对称（旋转/左右/上下/180°/不指定）；16 个主题（`T2I_THEMES`，标记已验证：双鲤绕莲、喜鹊登梅、月下玉兔、江南花窗猫，其余待验证）；随机；`<details>` 提示词预览；5000 字上限；`run/t2i-ui/native.js` 为规范副本。
- 检测器（`t2iAnalyze`，512px 红掩膜）：保留同事径向白环深度（仅圆形用）、整幅/内圈对称 IoU、最佳 k 折、8连通显著片/最大片占比；**修复方形**：`square_frame_depth` 用红掩膜 bbox 向内逐圈（4px）环带密度“外框均值/5–9圈谷值”求方框分离度，`sqOuter≥0.35 && square_frame_depth≥0.45` 判方框倾向；增加 `neutral_ratio`（max−min<20 且 max<245 的中性灰/影像素占比，>1.5% 警告灰底/投影）；报告/短标签明确写“倾向/近似/估算”，不输出“连通→阳/阴刻”建议，提示可载入后自动补桥；报告脚注说明不识别元素数量或折痕伪影。
- 批量方案：按 型制分(2) + 连通(1.5/0.8) + 内圈近似对称 IoU − 灰影(0.5) 给「★ 估算推荐」，UI 明示估算。
- 实测（3090、512/8步）：原生单张默认双鲤绕莲 seed2024 出图后短标签 `双环✓ · 中心≈0.69 · 单片`，报告显示径向白环深度0.75、近似对称IoU0.69、单连通、灰影0%、无报错，mask ink 390,618；批量2 seed42/43 均出标签并推荐 seed43（2片，估算推荐），无 pageerror。对历史实测图离线验证：C1 s42 → `双环✓·中心≈0.54·6片`（双环/断片提示符合视觉），C1 s2024 → `双环✓·中心≈0.69·单片`；C3 方形两张 → `方框✓`（修复同事径向误报）并标 `灰影`（中性灰3.5%/23.7%）；C6 年画 rot → `双环弱·中心≈0.38·基本单片`；O2 D8 s7 → 指标正常但审核已知折痕伪影，界面脚注明确不识别此类伪影。
- 未做：没有覆盖/替换原有默认自由流程；没有引入同事的旧版整文件；没有自动修复断片（提示用户载入画布后使用现有检测→自动补桥）；未逐一实测其余12个主题（已在界面标注待验证）。


## 11. 交互修订：阴阳刻按用户定义改为整幅简单取反（2026-12-20）

- 用户明确：阴刻就是“背景变成纸，原来是纸的地方镂空即可”，不要之前的“块面↔边界线条”语义化转换。`run/studio.html` 的 `$('yinyang').onclick` 已改为整幅二值取反：`next[i] = mask[i] ? 0 : 1`；再点一次还原；`save('阴阳刻转换')` 可撤销；不再自动 organicBridge（避免给反相结果额外添桥线）；`#yinyangInfo` 文案改为“背景成为纸面，原纸面位置镂空；再点一次可切回”。
- 实测（B_maodie_jianjie_s1101 载入）：反转前 ink=317,707（1片），反转后 ink=730,869 = 1024²−317,707（整幅互补），再点一次回到 317,707；无 console/pageerror。透明 PNG 导出为红纸满幅 + 原纸形浅色镂空（原孔洞回到纸色）。


## 12. 展示片第四轮修订（2026-12-20）

- 成片 `video/纸上生花-交互式剪纸设计演示.mp4`（240.00s，1920×1080/30fps，H.264+AAC，约71.0MB）；25 片段，15 处 0.55s 叠化，无人物主题；配乐仍 Ripples (CC BY 4.0)。
- 字幕解说全面改为自然讲解版（参考 `lieflat-less-ai-tone` 去 AI 腔原则并检索字幕/旁白类技能；不照读 prompt/参数清单）；章节与对比页副标题同步口语化。
- 交互最后一段按用户要求调整：梅花纹样替换展示并放大 → 撤销→重做→再撤销，恢复干净原图（日志确认连通片面积恢复原始 `[298594,17438,586,583,18]`）→ 后续拉形/蝴蝶局部变换/换色/多图层/补桥/阴阳刻全部无梅花 → 干净花猫检测4片、自动补桥3条曲线 4→1 片 → 阴阳刻整幅取反红底白形并还原 → 左侧构图「方形窗花」+勾「外轮廓」点击重新成形，得到 `方形外框·不对称主体·回纹角花方窗框`（单连通，302ms）→ 再进入四种布景预览与 PNG/SVG/JC 真实导出（均带方形轮廓）。文档见 `video/README.md`、`video/分镜脚本.md`。

## 13. 展示片第五轮修订（2026-12-20）

- 按要求删除写实锦鲤的 60% 调整与 60% 结果段（`app3_real_adjust`、`app3_real_result2` 从时间线移除，成片 23 片段）；第三章只展示默认 100%/12步的平面剪纸锦鲤结果，延长结果展示与结尾字幕，不再出现滑杆调档。
- 蝴蝶图层：魔棒选蝴蝶→复制到新层→移动新层蝴蝶至左上（约 -430,-95）与底图蝴蝶错开→隐藏底图只余新蝶→显示底图→合并图层；合并后连通片 `[302634,17444,17444,586,583]`，最终保留两只蝴蝶（各17,444 px）；后续补桥 5→1（4条曲线）、阴阳刻、方形轮廓、布景与导出全程两只蝴蝶。
- 重新录制 ch3、ch5 并重排节奏，最终成片 240.000s、1920×1080/30fps、H.264+AAC、约70.1MB（70,100,881 B），全片解码无错误；README 与 分镜脚本 已更新为第五轮实际字幕与时间线。
