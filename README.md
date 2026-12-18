<div align="center">

<img src="lumen/assets/app/cutcat.png" alt="CutCat Logo" width="84" />

# CutCat · 剪辑猫 Studio

**免费、本地优先、融合达芬奇调色 · 剪映剪辑 · Wink 美颜 · 内置 AI Agent 与 MCP 接口的原生桌面视频剪辑软件**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/UI-PySide6%20Native-41CD52?logo=qt&logoColor=white)
![FFmpeg](https://img.shields.io/badge/Engine-FFmpeg%20HDR%2F10--bit-007808?logo=ffmpeg&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-JSON--RPC%202.0%20(18%20Tools)-8A6BFF)
![Platform](https://img.shields.io/badge/Platform-Windows%2011%20%7C%20macOS-1F1F2E)
![License](https://img.shields.io/badge/License-Free%20%2F%20No--Sale-6B4CD8)

[核心亮点](#-核心功能亮点一览) · [图文功能详解](#-图文功能详解) · [MCP 与内置 Agent](#-mcp-本地接口与内置剪辑-agent) · [安装与运行](#-下载与快速开始) · [支持作者](#-支持与打赏作者)

<br/>

<img src="docs/assets/showcase/02-studio-workspace-davinci.png" alt="CutCat 剪辑猫 Studio 主工作台" width="100%" />

</div>

---

## ✨ 项目简介

**CutCat（剪辑猫）** 是一款完全免费、纯本地运行的专业桌面非线性视频剪辑软件，基于 **Python 3.12 + PySide6 原生桌面框架 + FFmpeg 高精度渲染引擎** 构建：

- **无水印、无会员墙、无强制云端上传**：所有工程、素材、预览与导出 100% 在本机完成，保护创作者隐私。
- **集百家之长**：结合 **DaVinci Resolve（达芬奇）** 的工程管理与电影级色轮/蒙版/抠像/示波器、**剪映（CapCut）** 的高效图标流与多布局竖屏/双屏体验、**Wink** 的全维度人像美颜，以及面向 AI 时代的 **内置剪辑 Agent + 标准 18 工具 MCP 服务端**。
- **广色域与 HDR 通用兼容**：像达芬奇一样开箱兼容 Sony / iPhone / 相机实拍的 **HLG HDR (`arib-std-b67`)、PQ HDR10 (`smpte2084`)、BT.2020、Display P3、BT.601 及 90° 竖拍旋转素材**，预览与导出全自动执行 Hable 色调映射与正确竖屏方向还原。

---

## 📋 核心功能亮点一览

| 模块 | 核心能力 |
| :--- | :--- |
| 🏠 **达芬奇式工程管理 & 自由画幅规格** | 启动即进入可视化工程库；新建工程支持 **画幅比例 × 分辨率 × 帧率** 自由组合（含 16:9 / 9:16 / 1:1 / 4:3 / 3:4 / 21:9 / 2.39:1 与 720p~4K、23.976~120fps），或勾选 **默认随首段入轨影片自适应**；缩略图卡片/列表双视图、星标收藏与主页快捷返回 |
| 🖥️ **5 套专业多布局 & 监视器缩放/高清静止** | **标准横屏 / 9:16 竖屏剪辑 / 剪辑优先 / 调色精修 / 双屏剪辑**；主监视器支持 **滚轮/按钮 25%~600% 及 1:1 原像素放大缩小 + 拖动平移**、**非播放状态自动升级全分辨率高清静止帧**、**画面内直接拖拽调整贴纸与字幕位置**（支持中线磁吸与角点缩放） |
| 🤖 **Freefall 风格多模态内置 Agent + 标准 MCP** | **「本地 AI」内置剪辑 Agent** 与顶部 **「AI剪片」** 共用双层决策引擎，支持 **🎙️ 语音直接剪片**、**👁️ 看当前画面实时视觉感知（逆光/人脸/曝光自动优化）** 与 **6 大厂商一键预设**；内置 **18 项剪辑工具的 JSON-RPC 2.0 MCP 服务**（`127.0.0.1:18765/mcp` + stdio） |
| 🔐 **AI 配置自动持久化** | 自定义模型 API（Windows 上经 **DPAPI 加密**，绝不写入 `.lumen` 工程）、本地 Qwen/MiniLM 模型校验记录、成片引擎与 MCP 偏好一次配置自动保存，重启免重复配置 |
| 🎨 **达芬奇级专业调色** | **多组大色轮**（一级 2×2 大轮、Log 阴影/中灰/高光轮、210px 单轮精调）、色彩增强与中间调细节、RGB/色相曲线、3D `.cube` LUT 导入导出、一键自动调色、镜头色彩匹配、实时 RGB 分量/波形/矢量示波器 |
| 🎭 **蒙版 · 透明度 · 空间抠像** | 7 种羽化/反转几何蒙版（椭圆/矩形/线性/镜面/爱心/星形）、不透明度、7 种混合模式（滤色/正片叠底/叠加/变亮/变暗/线性减淡）、色度/色彩/亮度空间抠像与智能去溢色 |
| 🎞️ **多轨剪辑 · 特效轨 · 复合片段** | 独立可自由拉伸/分割的 **特效轨道（`+FX`）**、**嵌套复合片段**（支持双击进入子时间线编辑并保存返回、递归嵌套与一键拆解）、视频编组、音画联动/分离/J-L 剪辑、曲线变速、**光流法 / 帧融合智能补帧** |
| ✨ **Wink v3.1 五官追踪人像美颜** | 内置轻量 MIT 协议 **YuNet 五官关键点追踪**（8.7 ms/帧）、画面可点击紫框与 **「区分人像」圆形头像选择器**；19 项精修（含瘦颧骨/小脸/瘦鼻/3D 补光灯）、**双尺度双边金字塔 + 双三次 Catmull-Rom 液化 + 去油光 + 亮眼双曲线**、美颜总强度、按住对比原图、7 套内置配方与「我的配方」保存 |
| 🪄 **特效 · 转场 · 贴纸 · 字幕 · 音效** | 剪映式分类图标网格（画面/人物/面部/转场特效 + **AE 插件预设兼容**）、花字字幕预设 + 离线语音识别 + Qwen 字幕校对 + MiniLM 语义搜索 + CC0 分类音效库 |
| 🎥 **全格式导入与专业导出** | 兼容 MP4 / MOV / MKV / MXF / TS / FLV / WebM 等格式及 HLG/PQ/BT.2020/P3/旋转元数据，自动过滤 macOS `._*` 垃圾文件；支持 **H.264 / HEVC / AV1 / ProRes 422 HQ 10-bit / 4K & 8K** 及 **FCPXML / EDL / SRT / 音频混音** 导出 |

---

## 🖼️ 图文功能详解

### 1. 达芬奇风格工程管理（Project Manager）+ 顶部主页入口

参考达芬奇工作流：打开软件即可在可视化工程库中管理所有 `.lumen` 工程，编辑过程中随时点击顶部栏 **「简易 | 专业」右侧的主页图标**（或按 `Ctrl+Shift+H`）返回工程管理。

- **缩略图封面卡片**：保存工程时自动抓取实时画面作为封面，新工程自动渲染清晰画幅线框，直观标注分辨率、帧率、片段数与时长。
- **高效检索与整理**：支持全部工程 / 最近打开 / 星标收藏分类、关键词实时搜索、修改时间/名称/分辨率排序、卡片/列表双视图切换，以及 4 套常用画幅一键新建模板。

<img src="docs/assets/showcase/01-project-manager.png" alt="达芬奇风格工程管理" width="100%" />

---

### 2. 9:16 竖屏剪辑布局 · 剪辑猫内置 Agent · 18 工具本机 MCP 接口

专为短视频与 AI 协作打造：**竖屏剪辑模式**将左侧扩展为通高 9:16 大监视器，右侧紧凑排布媒体库、检查器与多轨时间线。

- **直接用中文/英文和内置 Agent 对话剪辑**：例如输入 *「改成9:16竖屏，应用青橙电影调色，加自然清透美颜和柔光特效轨道，添加字幕“CutCat 剪辑猫”」*，内置 Agent 将自动编排并执行多步真实剪辑工具，每一步都支持 `Ctrl+Z` 撤销。
- **统一引擎**：顶部 **「AI剪片」** 与 **「本地 AI → 剪辑猫内置 Agent」** 共用同一套 Agent 引擎；无外部 API 时可 100% 离线使用，配置好自定义模型 API 后可无缝增强智能规划能力。
- **一键开启本机 MCP 服务**：勾选开启即可在 `http://127.0.0.1:18765/mcp` 对外提供 18 项标准 MCP 剪辑工具（带 Cross-Origin CSRF 防护），点击「复制 MCP 配置」即可接入外部 AI 客户端。

<img src="docs/assets/showcase/03-portrait-agent-mcp.png" alt="9:16 竖屏布局、内置 Agent 对话剪辑与本机 MCP 接口" width="100%" />

---

### 3. 双屏剪辑模式（独立实时副屏监视器）

在顶部布局切换栏选择 **「双屏剪辑」**，主屏立即释放全部空间给多轨时间线与专业检查器，同时弹出与主界面视觉统一的独立副屏监视器窗口：

- 实时同步时间线画面与时间码，支持安全框参考线开关、单帧步进（`−1f` / `+1f`）、一键「移至第二屏幕」与 `F11` 全屏监看。

<img src="docs/assets/showcase/04-dual-screen.png" alt="双屏剪辑模式与独立副屏监视器" width="100%" />

---

### 4. 达芬奇级专业调色 · 多组大色轮 · 蒙版与空间抠像

在「画面 → 颜色」与「画面 → 蒙版/抠像」页签中，将达芬奇标志性的专业色彩与合成能力带入轻量桌面端：

- **三套色轮工作模式**：**一级色轮（2×2 大轮：暗部/伽马/增益/偏移）**、**Log 色轮（阴影/中灰/高光 + 色彩增强 & 中间调细节）**、**210px 单轮精调放大模式**，均配滚轮精细调节，且点击滑块后按空格键正常播放不误重置。
- **蒙版、混合模式与空间抠像**：不透明度滑块、7 种混合模式、7 种羽化可反转几何蒙版，以及色度/色彩/亮度空间抠像与智能去溢色。

<img src="docs/assets/showcase/05-davinci-color-mask.png" alt="达芬奇多组大色轮与蒙版抠像面板" width="100%" />

---

### 5. Wink 全功能人像美颜 · 剪映式画面编辑 · 智能补帧与特效库

- **Wink 全功能人像美颜**：独立「美颜」页签在简易与专业模式中均可使用，内置自然清透、韩系冷白、元气蜜桃、质感高级、漫剪通透 5 套一键风格及美肤/美型五官/画质修复精细滑块。
- **画面编辑与智能补帧**：集成画布变换、曲线变速、画中画、关键帧、定格、倒放、复制/粘贴属性，以及 **光流法 / 帧融合智能补帧**。
- **多分类图标特效库 + 独立特效轨 + 嵌套复合片段**：特效支持直接加在片段上，也可通过时间线 **`+FX`** 放到独立特效轨道自由拖拽拉伸覆盖下方全部视频轨；支持多片段打包为 **嵌套复合片段**（双击进子时间线修改并保存返回、一键拆解）及 **AE 插件预设兼容**。

<img src="docs/assets/showcase/06-wink-beauty-effects.png" alt="Wink 人像美颜、画面编辑与特效分类图标库" width="100%" />

---

## 🔌 MCP 本地接口与内置剪辑 Agent

剪辑猫内置标准 **Model Context Protocol (JSON-RPC 2.0)** 服务端，支持以下两种接入方式：

1. **GUI 实时 HTTP 模式**（推荐）：在软件右侧「本地 AI → MCP 本地服务接口」勾选启用，即可在 Claude Desktop / Cursor / Antigravity 等客户端中配置：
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
2. **命令行 stdio 模式**（无需打开 GUI，直接操作 `.lumen` 工程）：
   ```bash
   python -m lumen.mcp_server --project path/to/your_project.lumen
   ```

**已开放的 18 项可撤销 MCP 剪辑工具**：
`get_project_state` · `list_media` · `set_canvas_size` · `add_clip` · `split_clip` · `trim_clip` · `delete_clips` · `set_clip_speed` · `apply_color_grade` · `apply_mask_and_key` · `apply_beauty` · `add_fx_track_clip` · `add_caption` · `group_clips` · `create_compound_clip` · `assemble_movie_draft` · `undo` · `redo`

---

## 🚀 下载与快速开始

### 方式一：下载 Windows 测试版安装包（免配 Python 环境）

前往本仓库右侧 **[Releases](https://github.com/liangtovi-debug/CutCat/releases)** 下载最新版 `CutCat-Studio-Beta-Windows-*.zip`：
1. 解压压缩包到本地目录；
2. 确保系统已安装 **FFmpeg 与 ffprobe**（加入系统 `PATH` 即可，支持 Winget / Chocolatey / 官方预编译包）；
3. 双击 `LumenEdit-Draft.exe` 启动剪辑猫（启动即进入达芬奇风格工程管理）。

### 方式二：从源码运行（Windows / macOS）

```bash
# 1. 克隆仓库
git clone https://github.com/liangtovi-debug/CutCat.git
cd CutCat

# 2. 创建 Python 3.12 虚拟环境并安装依赖
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS:
# source .venv/bin/activate
python -m pip install -e .

# 3. 确认本机已安装 FFmpeg 与 ffprobe，启动剪辑猫
python -m lumen
```

> **提示**：建议先使用备份素材体验；可选本地语音转写（Whisper）、离线 TTS（Kokoro）及本地大模型（Qwen / MiniLM）均不自动联网下载，可在「本地 AI → 组件向导」中按需配置，一次校验自动保存。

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
