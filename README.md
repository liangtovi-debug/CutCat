<div align="center">

<img src="lumen/assets/app/cutcat.png" alt="CutCat Logo" width="84" />

# CutCat · 剪辑猫 Studio

**免费、本地优先的原生桌面专业视频剪辑软件：左右分离影院级多布局 · 4K 原画实时预览 · 专业色轮与 3D LUT 调色 · AI 人像精修美颜与 DirectML 实时抠像 · 内置多模态剪辑 Agent 与 18 工具本机 MCP**

![Version](https://img.shields.io/badge/Release-v0.9.0--beta.8-7B5CF5)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/UI-PySide6%20Native-41CD52?logo=qt&logoColor=white)
![FFmpeg](https://img.shields.io/badge/Engine-FFmpeg%206%2F7%2F8%20HDR%2F10--bit-007808?logo=ffmpeg&logoColor=white)
![DirectML](https://img.shields.io/badge/AI%20Matting-DirectML%20%2B%20MODNet-0078D4)
![MCP](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20(18%20Tools)-8A6BFF)
![Platform](https://img.shields.io/badge/Platform-Windows%2011%20%7C%20macOS-1F1F2E)
![License](https://img.shields.io/badge/License-Free%20%2F%20No--Sale-6B4CD8)

[v0.9.0-beta.8 升级亮点](#-v090-beta8-专业非编全能力补齐升级) · [核心功能一览](#-核心功能亮点一览) · [图文功能详解](#-图文功能详解) · [MCP 与内置 Agent](#-mcp-本地接口与内置剪辑-agent) · [下载与安装](#-下载与快速开始) · [支持作者](#-支持与打赏作者)

<br/>

<img src="docs/assets/showcase/02-studio-workspace-color.png" alt="CutCat 剪辑猫 Studio 2.2 主工作台" width="100%" />

</div>

---

## ✨ 项目简介

**CutCat（剪辑猫 Studio）** 是一款完全免费、纯本地运行的专业桌面非线性视频剪辑软件，基于 **Python 3.12 + PySide6 原生桌面框架 + QtAV/OpenGL 实时管线 + DirectML/OpenColorIO 2.6 + FFmpeg 高精度渲染引擎** 构建：

- **无水印、无会员墙、无强制云端上传**：所有工程、素材、美颜抠像、预览与导出 100% 在本机完成，保护创作者隐私。
- **一体化专业剪辑工作流**：集可视化工程管理、左右分离高效素材与检查器架构、多布局（横屏 / 9:16 竖屏 / 双屏专业四联示波器）、电影级多组色轮/曲线/3D LUT 调色、蒙版与空间抠像、全维度人像精修美颜与保守边界美体、独立特效轨道与复合片段，以及面向 AI 时代的 **内置剪辑 Agent + 标准 18 工具 MCP 服务端** 于一身。
- **广色域与 HDR 通用兼容**：开箱兼容主流相机与手机实拍的 **HLG HDR (`arib-std-b67`)、PQ HDR10 (`smpte2084`)、Apple Log 1、BT.2020、Display P3、BT.601 及 90°/270° 竖拍旋转素材**，预览与导出全自动执行色调映射与正确方向还原。

---

## 🆕 v0.9.0-beta.8 专业非编全能力补齐升级

1. **专业时间线操控：`V` 选择 / `C` 剃刀直切 · 通用波纹修剪 (`R`) · 轨道独奏 `S` & 高度切换**
   - 时间线新增 **`V`（选择）/ `C`（剃刀直切）** 双工具模式（剃刀模式下悬停片段实时显示切刀引导线，单击即精准切断片段或音画关联对）；新增 **`R` 波纹修剪模式**（拖边裁剪自动平移同轨后续片段，零空隙），补齐 `Shift+Delete` 波纹删除与 `Alt+X` 清除选区快捷键。
   - 每条轨道头新增可点击 **`S`（独奏）** 按钮，工具栏支持 `↕` 三档轨道高度切换（紧凑 / 标准 / 加高）。
2. **GPU 硬件加速 H.265 导出 · `I→O` 区间导出 · 动态 GIF 与 PNG 无损序列帧**
   - 导出面板新增 **H.265 (HEVC) GPU 硬件加速（NVENC / AMF / QSV / VideoToolbox）** 与 **仅导出入出点选区（`I → O`）** 选项。
   - 新增 **两遍自适应调色板动态 GIF** 与 **无损编号 PNG 序列帧** 导出向导。
3. **跨轨调色调整图层（Adjustment Layer）& 音频等功率交叉淡化（Audio Crossfade）**
   - 时间线新增 **`+ 调色层`** 按钮，可在专用上层轨道放置全局调色与 3D `.cube` LUT 调整图层（双击即可编辑参数并实时烘焙 33³ 3D LUT 统一作用于下方全部视频轨道，支持 8-bit SDR 与 10-bit ProRes 导出）。
   - 新增 **音频等功率 / 线性 / 对数交叉淡化**，在相邻音频接缝处自动绘制 `✕` 过渡标记，彻底消除剪辑爆音。
4. **智能自动重构图（Auto-Reframe）· 12 套片头/字幕条模板 · 视频章节时间戳导出**
   - 新增 **16:9 ↔ 9:16 / 1:1 / 4:5 智能自动重构图**，结合人脸与视觉运动焦点追踪生成平滑满屏缩放/运镜关键帧，支持单步撤销。
   - 左侧字幕面板内置 **12 套开箱即用片头大字 / 下三分之一字幕条 / 霓虹卡拉OK / 金句卡片模板**；新增 **视频章节时间戳导出**（一键复制 `00:00` 章节目录、导出 `.txt`/`.srt`，并支持 FFmpeg 无损内嵌 MP4 章节元数据）。
5. **多机位同步剪辑 · 文本删词剪辑 · 时间线麦克风配音 · 工程打包归档与批量重连**
   - 正式打通菜单与命令面板直达 **多机位音频同步剪辑（Multicam）** 与 **文本删词口播粗剪（Transcript Editing）**。
   - 新增 **时间线麦克风配音录制（`🎙 配音`）**（3 秒倒计时 + 实时 dB 电平表 + 停止即自动插入当前播放头音轨）。
   - 新增 **工程与素材打包归档**（一键整理全部引用素材/LUT/贴纸 + SHA-256 校验清单导出便携 `.zip` 或文件夹）及 **批量重连离线素材**。

---

## 🆕 v0.9.0-beta.7 全功能补齐核心升级

1. **音频工作台闭环：语音降噪 · 免模型人声伴奏分离 · 轨道内联混音台**
   - 轨道混音引擎（`AudioStrip`）新增 **AI/频谱语音降噪（`highpass + afftdn`）**，并在右侧音频面板内置可折叠 **轨道混音台（人声降噪 / 3 段 EQ / 压缩器 / 完整多轨混音台直达）**，预览、分析与导出共享同一音频图。
   - 本地[音频拆分与降噪](docs/LOCAL_AUDIO.md)支持中置频段估算、Mid/Side 和 FFT 降噪。中置的乐器或环境声也可能进入估算轨。使用 Demucs 估算人声或 RNNoise 降噪需自行选择可信的本地组件。
2. **时间线可视化关键帧轨道 + 统一贝塞尔缓动曲线抽屉 & 多层逐字高亮字幕**
   - 时间线片段直接绘制 **运动（青色）/ 蒙版（金色）/ 音量（翠绿）菱形关键帧**，时间线工具栏一键展开 **`◆ 关键帧`** 统一编辑器（支持单帧打点/删点/拖动改时 + 交互式贝塞尔 P1/P2 手柄与 6 套缓动预设）。
   - 字幕系统升级支持 **逐字高亮（卡拉 OK）动画**、**半透明背景气泡框**、**立体阴影**与多轨道层叠标题，所见即所得直出 H.264 / HEVC / ProRes。
3. **AI 透明人像抠像 · 通用任意物体追踪 · 10-bit ProRes 人像美颜**
   - 右侧蒙版面板新增一键 **AI 透明人像抠像开关**（免绿幕 Alpha 通道直接叠轨）；新增 **通用物体追踪器**（框选任意非人脸物体，一键将轨迹绑定至画面蒙版、贴纸或字幕）。
   - 人像精修新增 **三频段多尺度去油光** 与对称精细融合，并正式打通 **ProRes 422 HQ 10-bit SDR 人像美颜导出**。
4. **专业剪辑操控与零门槛生态闭环**
   - 完整实现 **J / K / L 多倍速穿梭播放（−4× ～ +4×）**、媒体库右键 **一键生成 720p 代理** + 监视器 **`代理 / 原片`** 一键切换胶囊（导出始终自动使用原片）、批量导出队列直达。
   - 调色面板新增 **四节点可视化调色流（`01 基础 › 02 色轮 › 03 曲线 › 04 LUT`）**；新增 **离线品牌包（`.ccbrand.json`）**、**开源本地模型管理中心** 与 **FFmpeg 环境检测及引导安装向导**（支持自定义路径持久化与 Windows Winget 一键安装引导）。

---

## ✨ Studio 2.2 影院级界面与左右分离架构亮点

1. **Studio 2.2 影院级界面与左右分离架构全面重构**
   - **彻底分离左侧资源库与右侧检查器**：左侧 48px 图标导航条专注于资源供给（`媒体 / 音效 / 字幕 / 贴纸 / 特效 / AI`），右侧检查器采用 **5 个平铺直达标签**（`画面 | 调色 | 美颜 | 音频 | 蒙版`），切换左侧素材或特效库时不再打断右侧调色/美颜/音频精修。
   - **极简顶栏与纯净监看区**：顶栏画幅与布局合并为紧凑胶囊控件；监看区默认隐藏内联示波器与画面角标，配备全宽紫色进度条与单行悬浮图标播控，将最大视野留给画面本身。
   - **全新视觉组件库**：引入现代药丸开关（`ToggleSwitch`）、2 列宽幅渐变波形音效卡（支持一键试听与右下角 `+` 快捷入轨）、3 列图标特效库与底部置顶双按钮（`添加到特效轨道` / `应用到片段`）、右侧音频 2×2 智能处理开关卡片、媒体库底部折叠整理抽屉，以及自适应高度容器彻底消除面板留白。
2. **9:16 竖屏三栏工作区 & 双屏专业四联示波器升级**
   - **9:16 竖屏剪辑布局**：独立通高竖屏监看窗口搭配紧凑单行播控，与右侧美颜/调色参数自然贴合，短视频精修一气呵成。
   - **双屏专业模式**：主屏启用 **宽幅双栏调色台**（左侧 2×2 全部四组专业色轮 + 右侧实时 RGB 曲线编辑器首屏同屏直调）；副屏独立监看窗口升级 **专业 4-Up 示波器**（RGB 分量 / 亮度波形带 `100/75/50/25/0 IRE` 刻度、矢量示波器含肤色参考线、平滑 RGB 直方图）。
3. **人像精修美颜、4K 实时预览与轻量安装包**
   - 完整继承并打磨局部人像精修与保守边界美体（详见 [docs/PORTRAIT_PRECISION.zh-CN.md](docs/PORTRAIT_PRECISION.zh-CN.md)）、QtAV 4K 原画实时播放 + DirectML MODNet 实时抠像（256 / 384 / 512 预览精度可选）与 FFmpeg 6/7/8 全版本兼容。
   - Windows 成品瘦身安装包约 **`165 MB`**，完整内置 DirectML、OpenColorIO 2.6、QtAV、MODNet、YuNet 与 FriBidi。

---

## 📋 核心功能亮点一览

| 模块 | 核心能力 |
| :--- | :--- |
| 🏠 **可视化工程管理 & 自由画幅规格** | 启动即进入工程库；新建工程支持 **画幅比例 × 分辨率 × 帧率** 自由组合（含 16:9 / 9:16 / 1:1 / 4:3 / 3:4 / 21:9 / 2.39:1 与 720p~4K、23.976~120fps），或勾选 **随首段入轨影片自适应**；缩略图卡片/列表双视图、星标收藏与主页快捷返回 |
| 🖥️ **5 套专业多布局 & 4K 原画实时监视器** | **标准横屏 / 9:16 竖屏剪辑 / 剪辑优先 / 调色精修 / 双屏剪辑**；原生 QtAV + OpenGL 4K 实时监看，支持 **25%~600% 及 1:1 原像素缩放平移**、**暂停自动刷新满分辨率高清静止帧**、**画面内直接拖拽贴纸与字幕**（中线磁吸与角点缩放） |
| ✨ **全维度人像精修美颜 · 美体 · DirectML 抠像** | 内置轻量 **YuNet 五官关键点追踪**与 **「区分人像」头像选择器**；涵盖磨皮/美白/匀肤/红润/去黑眼圈/五官美型/去油光/祛痘/毛孔/泪沟法令纹光影修饰/防闪烁时序稳定/画笔局部保护；内置 **MODNet + DirectML** 实时人像抠像，支持按需导入本地校验模型解锁 478 点人脸网格、五官语义解析与保守边界美体塑形 |
| 🎨 **电影级专业调色 & OpenColorIO 2.6** | **多组专业色轮**（一级 2×2 四联大轮、Log 阴影/中灰/高光轮、210px 单轮精调）、双屏宽幅色轮+曲线同屏台、色彩增强与中间调细节、RGB/色相曲线、**OpenColorIO 2.6 原生 3D `.cube` LUT** 导入导出、一键自动调色、镜头色彩匹配、参考静帧分屏/卷帘对比、实时 4-Up 示波器 |
| 🎭 **蒙版 · 透明度 · 空间抠像** | 7 种羽化/反转几何蒙版（椭圆/矩形/线性/镜面/爱心/星形）、不透明度、7 种混合模式（滤色/正片叠底/叠加/变亮/变暗/线性减淡）、色度/色彩/亮度空间抠像与智能去溢色 |
| 🎞️ **多轨剪辑 · 独立特效轨 · 嵌套复合片段** | 独立可自由拉伸/分割的 **特效轨道（`+FX`）**、**嵌套复合片段**（双击进入子时间线编辑并保存返回、递归嵌套与一键拆解）、视频编组、音画联动/分离/J-L 剪辑、曲线变速、**光流法 / 帧融合智能补帧** |
| 🎧 **波形音效库 & 智能音频精修** | 109+ CC0 分类音效库配 2 列宽幅渐变波形试听卡；右侧音频面板集成增益快捷档位、实时电平表、淡入淡出，以及 **一键去静音气口 / -14 LUFS 响度标准化 / 人声自动闪避 / 自动音乐卡点** 2×2 智能卡片 |
| 🤖 **多模态内置剪辑 Agent + 标准 MCP 服务** | 左侧 **「AI」面板内置剪辑 Agent** 与顶栏 **「AI剪片」** 共用双层决策引擎，支持 **🎙️ 语音直接剪片**、**👁️ 画面视觉感知** 与离线/自定义模型规划；内置 **18 项剪辑工具的 JSON-RPC 2.0 MCP 服务**（`127.0.0.1:18765/mcp` + stdio），API 凭据在 Windows 上经 **DPAPI 加密**持久化 |
| 🪄 **分类图标特效库 · 贴纸 · 字幕 · 插件兼容** | 画面/人物/面部/转场分类图标特效库与外部视觉插件预设兼容；花字字幕预设 + 离线语音识别（Whisper）+ 离线配音（Kokoro）+ 本地字幕校对与语义检索 |
| 🎥 **全格式导入与专业导出** | 兼容 MP4 / MOV / MKV / MXF / TS / FLV / WebM 及 HLG / PQ / Apple Log / BT.2020 / P3 / 旋转元数据；支持 **H.264 / HEVC / AV1 / ProRes 422 HQ 10-bit / 4K & 8K** 及 **XML / EDL / SRT / 音频混音** 导出 |

---

## 🖼️ 图文功能详解

### 1. 可视化工程管理（Project Manager）+ 顶部主页直达

打开软件即进入可视化工程库，统一管理所有本地 `.lumen` 工程；编辑过程中随时点击顶栏 **「简易 | 专业」右侧的主页图标**（或按 `Ctrl+Shift+H`）返回工程管理。

- **缩略图封面卡片**：保存工程时自动抓取实时画面作为封面，新工程自动渲染清晰画幅线框，直观标注分辨率、帧率、片段数与时长。
- **高效检索与自由规格**：支持全部工程 / 最近打开 / 星标收藏、关键词搜索、卡片/列表双视图切换，以及画幅 × 分辨率 × 帧率自由组合新建模板。

<img src="docs/assets/showcase/01-project-manager.png" alt="可视化工程管理" width="100%" />

---

### 2. 左右分离主工作台：分类图标特效库 + 专业多组色轮调色

Studio 2.2 全面采用左右解耦布局：左侧专注于资源浏览与添加，右侧平铺 `画面 | 调色 | 美颜 | 音频 | 蒙版` 五大直达检查器，互不干扰。

- **左侧特效库**：支持实时搜索与分类筛选，3 列高亮图标卡片一目了然，底部置顶 **「添加到特效轨道」** 与 **「应用到片段」** 双操作按钮。
- **右侧专业调色**：配备现代药丸启用开关、1 行 5 卡电影风格预设、一键自动调色/镜头色彩匹配、一级 2×2 四联色轮、Log 色轮、210px 单轮精调、曲线与 OpenColorIO 3D `.cube` LUT。

<img src="docs/assets/showcase/02-studio-workspace-color.png" alt="Studio 2.2 特效库与专业调色主工作台" width="100%" />

---

### 3. 渐变波形音效库 + 2×2 智能音频精修工作区

左侧 2 列宽幅波形卡直观呈现每段音效的时长与动态包络，点击播放即时试听、点击右下角 `+` 一键插入时间线；右侧同步提供精准音频混音工具：

- **增益快捷组 & 实时电平条**：`静音 / -12dB / -6dB / 0dB / +3dB` 一键切换，配合顺滑增益滑块与淡入淡出控制。
- **2×2 智能音频处理卡片**：一键开启 **去静音气口**、**-14 LUFS 响度标准化**、**人声自动闪避（-8 dB）** 与 **自动音乐卡点标记**。

<img src="docs/assets/showcase/03-sounds-audio-workspace.png" alt="渐变波形音效库与右侧智能音频精修面板" width="100%" />

---

### 4. 9:16 竖屏三栏布局 + 全维度人像精修美颜

专为竖屏短视频与人像精修打造：切换 **「竖屏剪辑」** 后，界面自动排布为左侧素材+时间线、居中通高 9:16 大监看区、右侧人像美颜精修区。

- **人像精修与多维度美型**：顶部配备独立开关与「按住对比原图」，4 组风格化一键预设卡，细分美肤/面部/美妆/补光画质模块，底层支持去油光、祛痘、毛孔、眼袋泪沟法令纹光影修饰、防闪烁时序稳定、局部手动保护画笔，以及按需导入本地模型解锁 478 点人脸网格与保守边界美体塑形。

<img src="docs/assets/showcase/04-portrait-beauty-workspace.png" alt="9:16 竖屏三栏工作区与人像精修美颜面板" width="100%" />

---

### 5. 双屏专业模式：主屏宽幅色轮曲线台 + 副屏独立四联示波器

选择顶栏 **「双屏剪辑」**，主屏自动展开为宽幅双栏专业调色台——**左侧 2×2 四组色轮与右侧实时 RGB 曲线编辑器同屏并排调节**，无需反复切页：

<img src="docs/assets/showcase/05-dual-screen-color-deck.png" alt="双屏模式主屏宽幅四色轮与实时曲线调色台" width="100%" />

与此同时弹出风格统一的 **独立副屏监视器窗口**，支持一键「移至第二屏幕」与 `F11` 全屏监看，下方集成专业 **4-Up 示波器**（含 `100/75/50/25/0 IRE` 刻度的 RGB 分量与亮度波形、带肤色参考线的矢量示波器以及平滑 RGB 直方图）：

<img src="docs/assets/showcase/06-dual-screen-scopes-monitor.png" alt="双屏模式副屏独立监视器与专业四联示波器" width="100%" />

---

## 🔌 MCP 本地接口与内置剪辑 Agent

剪辑猫内置双层决策剪辑 Agent 与标准 **Model Context Protocol (JSON-RPC 2.0)** 服务端：

- **直接用自然语言对话剪辑**：在左侧 **「AI」** 面板或顶栏 **「AI剪片」** 输入指令（如 *「改成 9:16 竖屏，应用青橙电影调色，加自然清透美颜和柔光特效轨道，添加字幕“剪辑猫 Studio”」*），Agent 将自动编排并调用多步真实剪辑工具，每一步均可 `Ctrl+Z` 撤销；无外部 API 时可 100% 离线使用，也可配置自定义大模型与视觉/语音模型增强规划能力。
- **GUI 实时 HTTP MCP 模式**（推荐）：在「AI → MCP 本地服务接口」勾选启用，即可在任意支持标准 MCP 的 AI 客户端中配置接入：
  ```json
  {
    "mcpServers": {
      "cutcat": {
        "url": "http://127.0.0.1:18765/mcp",
        "transport": "http"
      }
    }
  }
  ```
- **命令行 stdio MCP 模式**（无需打开 GUI，直接操作 `.lumen` 工程）：
  ```bash
  python -m lumen.mcp_server --project path/to/your_project.lumen
  ```

**已开放的 18 项可撤销 MCP 剪辑工具**：
`get_project_state` · `list_media` · `set_canvas_size` · `add_clip` · `split_clip` · `trim_clip` · `delete_clips` · `set_clip_speed` · `apply_color_grade` · `apply_mask_and_key` · `apply_beauty` · `add_fx_track_clip` · `add_caption` · `group_clips` · `create_compound_clip` · `assemble_movie_draft` · `undo` · `redo`

---

## 🚀 下载与快速开始

### 方式一：下载 Windows 测试版安装包（免配 Python 环境）

前往本仓库右侧 **[Releases](https://github.com/liangtovi-debug/CutCat/releases)** 下载最新版 `CutCat-Studio-Beta-Windows-*.zip`（v0.9.0-beta.8 瘦身版约 165 MB，内置 OpenCV / PySide6 / FriBidi / MODNet / YuNet）：
1. 解压压缩包到本地目录；
2. 双击 `LumenEdit-Draft.exe` 启动剪辑猫（若本机尚未安装 **FFmpeg 与 ffprobe**，可在顶部 **帮助 → FFmpeg 环境检测与安装向导** 中指定本机路径或通过 Winget 一键安装引导，兼容 FFmpeg 6 / 7 / 8）。

### 方式二：从源码运行（Windows x64 / Apple Silicon Mac）

推荐用 Python 3.12 和独立虚拟环境。Mac 需要 Xcode 命令行工具，Windows 需要 Visual Studio C++ 构建工具。请先进入包含当前 Mac 改动的干净检出目录。

在 macOS 上执行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,build]'
python scripts/provision_caption_runtime.py --build
# 使用已安装的完整 FFmpeg 和 ffprobe，例如 Homebrew 的 ffmpeg@7
export PATH="$(brew --prefix ffmpeg@7)/bin:$PATH"
python scripts/provision_ffmpeg.py --report build/ffmpeg-provenance.json
python -m lumen
```

在 Windows PowerShell 上执行以下命令，另需准备 FFmpeg 和 ffprobe。

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[test,build]"
python scripts/provision_caption_runtime.py --build
python -m lumen
```

[Mac 编译和本地验证说明](docs/MAC_STUDIO_BUILD.zh-CN.md) 包含 Finder 的工具查找方式、字幕依赖、归档验证和当前限制。

> **提示**：建议先使用备份素材体验；可选本地语音转写（Whisper）、离线 TTS（Kokoro）、本地大模型（Qwen / MiniLM）及进阶人像模型（478 点人脸网格 / 五官语义 / 身体姿态）均不自动联网下载，可在界面向导中按需导入本地文件并经 SHA-256 校验后使用。

---

## 📜 许可说明

- 本项目采用 **CutCat 使用、修改及禁止售卖许可**（详见 [LICENSE](LICENSE) 与 [docs/LICENSING.md](docs/LICENSING.md)）：任何人均可免费使用、修改与免费分发，**禁止售卖本软件及其修改版本**；使用剪辑猫创作的视频作品归创作者所有，不受商业限制。
- 仓库内标明 CC0 的音效资源与 Apache-2.0 许可文件各自遵循其原始许可条款。

---

## ❤️ 支持与打赏作者

> **因软件完全免费，所以作者没有收入，若有能力者打赏一些，以让作者平衡下开发成本不胜感激，也让作者有更新的动力。**

<div align="center">

| 支付宝 (Alipay) | 微信支付 (WeChat Pay) | USDT (TRON · TRC20) |
| :---: | :---: | :---: |
| <img src="docs/assets/donate/alipay.jpg" alt="支付宝收款码" width="220" /> | <img src="docs/assets/donate/wechat.png" alt="微信支付收款码" width="220" /> | <img src="docs/assets/donate/usdt-trc20.jpg" alt="USDT TRC20 收款码" width="220" /> |
| 支付宝扫一扫支持作者 | 微信扫一扫支持作者 | `TK4apXN935rJiDZyeAa8k8BrtpfuvCwJca` |

</div>
