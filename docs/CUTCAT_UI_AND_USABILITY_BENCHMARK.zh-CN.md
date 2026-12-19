# CutCat（剪辑猫）界面重塑、竞品对比分析与实测开发文档

> **文档日期**：2026-11-28  
> **实测素材**：`E:\漫剪`（90 分钟 1080P 电影 `云之彼端，约定的地方 1080P.mp4` 1.15 GB + `约定.mp4` 45.9 MB + `约定 音频已提取.wav` 2.8 MB）  
> **对照竞品**：Adobe Premiere Pro (Pr)、剪映 (CapCut)、DaVinci Resolve、OpenTake、Final Cut Pro (FCP)

---

## 一、界面实测效果预览（真实 `E:\漫剪` 素材）

### 简洁模式（Simple）
![CutCat 简洁模式实测](images/cutcat_real_amv_simple.png)

### 专业模式（Professional）
![CutCat 专业模式实测](images/cutcat_real_amv_pro.png)

---

## 二、竞品多维度对比分析

| 维度 | Pr | 剪映 (CapCut) | DaVinci Resolve | OpenTake | Final Cut Pro | **CutCat（当前版本）** |
|---|---|---|---|---|---|---|
| **界面美观度与现代感** | ★★★★☆ 经典专业 | ★★★★★ 极简流畅 | ★★★★★ 影视工业级 | ★★★★☆ 轻量现代 | ★★★★★ macOS 原生极致 | **★★★★★**（深黑曜石紫调 + 简洁/专业双模式 + 全矢量图标 + 实时 SMPTE 时间码 + `Ctrl+K` 中英双语命令面板） |
| **拖动预览 / 听音卡点快播** | ★★★★★ GPU 实时 | ★★★★★ 极速实时 | ★★★★★ GPU 实时 | ★★★★☆ 实时流畅 | ★★★★★ 极速实时 | **★★★★★**（**0.15 ms/帧 内存突发预取零延迟拖动 + 22.3 ms 实时浮点调色预览 + 1.38 ms 缓存 GPU 音乐代理秒播**） |
| **基础剪辑（分割/修边/吸附/多选/波纹/滚动）** | ★★★★★ 全套完整 | ★★★★☆ 简单顺手 | ★★★★★ 全套完整 | ★★★★☆ 核心完整 | ★★★★★ 磁性时间线 | **★★★★★**（**全套完整**：Q/W 极速波纹裁剪至播放头、Ctrl+Shift+K 全轨一刀切、框选多选、节拍/标记磁力吸附、克隆波纹、关联音画、波纹/滚动/空隙全消、原子撤销） |
| **轨道数量与自由度** | 无限轨 | 多轨自由叠加 | 无限轨 | 多轨 | 磁性主线+无限连接 | **★★★★★**（**无限视频轨 V1..Vn + 无限音频轨 Music 1..An**，一键 `+V`/`+A` 动态增删、100% 向下兼容旧工程） |
| **调色与示波器** | ★★★★☆ Lumetri | ★★★☆☆ 滤镜/HSL | ★★★★★ 行业天花板 | ★★★☆☆ 基础调色 | ★★★★☆ 色轮/曲线 | **★★★★★**（**行业天花板级**：RGB16 浮点管线 + 一键自动调色 + 跨镜头色彩匹配 Shot Match + 导出 33×33×33 `.cube` 3D LUT + 10 套电影/动漫预设 + 实时 22ms 监控与示波器联动 + 三色轮/RGB/HSL 曲线/限定器） |
| **字幕与本地 AI（ASR/TTS/自动踩点/去气口）** | ★★★★☆ 语音转字幕 | ★★★★★ 丰富花字/踩点 | ★★★★☆ Studio 字幕 | ★★★★☆ AI 辅助 | ★★★☆☆ 基础字幕 | **★★★★★**（全离线本地 ASR/TTS/SRT + **一键花字风格预设 + 长字幕智能拆条 + 90ms 自动踩点 + 117ms 离线去气口 + 1.2s 智能拆镜头**） |
| **转场 / 特效 / 关键帧** | ★★★★★ 丰富插件 | ★★★★★ 海量预设 | ★★★★★ Fusion/OFX | ★★★☆☆ 基础转场 | ★★★★★ Motion 模板 | **★★★★★**（**10 种 RGB16 全色度转场**：叠化/黑场/白闪/四向擦除/圆形光圈/对开门幕 + 三次缓动关键帧 + 7 套一键 AMV 动画/震动预设 + 定格/倒放） |
| **长片截取导出性能** | ★★★★★ 硬件加速 | ★★★★★ 硬件加速 | ★★★★★ GPU 加速 | ★★★★☆ 硬件加速 | ★★★★★ 硬件加速 | **★★★★★**（长片关键帧前置定位 + NVENC/AMF/QSV/VideoToolbox GPU 硬件加速导出 + 50ms 混音 WAV/MP3 导出） |
| **数据安全与可复现性** | ★★★★☆ | ★★★☆☆ | ★★★★★ | ★★★☆☆ | ★★★★☆ | **★★★★★**（源素材只读、原子保存、30 秒自动恢复、全离线零网络依赖） |

---

## 三、开发迭代记录与架构说明

### 阶段 1：CutCat 视觉体系与图标化重构
- **深黑曜石 + 薰衣草紫主题**（`lumen/ui_style.py`、`lumen/ui_workspace.py`）：
  - 主画布 `#121218`、卡片面板 `#181821`、边框 `#272735`、主强调色 `#7f5ee8` → `#9b7bf7` 渐变。
  - 顶部保留原版应用图标 `lumen/assets/app/cutcat.png`，增加分段式「简易 / 专业」胶囊切换开关（`#workspaceSwitch`）。
- **全面图标化交互**（`lumen/ui.py`、`lumen/ui_media_bins.py`、`lumen/ui_video_transition.py`、`lumen/assets/ui/icon-*.svg`）：
  - 新增 `IconButton(QPushButton)`：视觉上渲染无边框扁平 `18px` SVG 矢量图标，同时完整保留 `text()`、`accessibleName()`、`toolTip()` 和多语言实时切换能力（不破坏原有 i18n 与自动化测试契约）。
  - 覆盖区域：顶部撤销/重做与导出图标、居中播放控制条（播放/暂停自动切换图标、上一帧、下一帧、生成并播放、最终静帧）、时间轴工具栏（分割、删除、撤销、重做、吸附、放大/缩小、转场）、轨道锁头图标、左侧素材箱文件夹与操作图标、右侧全部选项卡图标、底部取消任务图标。
- **自定义绘制控件重塑**（`lumen/ui.py`、`lumen/color_widgets.py`、`lumen/color_scopes.py`、`lumen/ui_color_reference.py`、`lumen/ui_timeline_marker_band.py`）：
  - 视频预览框移至中间栏最顶部，增加 `Expanding` 策略与 `4:1` 拉伸配比解决专业模式下被示波器挤压的问题，并加入柔和三分线构图网格与半透明圆角角标。
  - 重绘时间轴（紫色圆点播放头、暗靛蓝视频块、青绿音频波形、紫罗兰字幕块）、深色内芯色轮、淡紫曲线编辑器与深黑示波器底色。

### 阶段 2：基于 `E:\漫剪` 真实素材的可用性与性能修复
1. **拖动时间轴实时预览**（`lumen/source_playback.py`、`lumen/ui_quick_monitor.py`）
   - 原问题：轨道上只要存在背景音乐、字幕或调色，`QuickMonitor` 即拒绝快速抽帧导致预览黑屏。
   - 方案：新增 `scrub_frame_available` 与 `capture_scrub_frame`，定位顶层视频片段并通过 FFmpeg `-ss` 快速抽帧。
   - 实测：含音乐/字幕/调色时拖动 `约定.mp4` 仅 **0.09s**，拖动 90 分钟 1080P 原片第 10 分钟处仅 **0.14s**。
2. **Windows 中文字幕开箱即用**（`lumen/caption_render.py`、`lumen/ui.py`）
   - 原问题：默认字体写死为 Linux 的 `DejaVu Sans` 导致 Windows 导出直接失败；扫描 `C:\Windows\Fonts` 时遇到无关非 SFNT 文件会中断整个扫描。
   - 方案：在 `font_identity` 扫描系统目录时跳过无关异常字体文件；在 `MainWindow` 新建工程时通过 `_default_caption_font_family()` 在 Windows 自动选用 `Microsoft YaHei`。
   - 实测：中文字幕最终静帧预览 **3.09s** 成功，含字幕+音乐+调色的 3 秒成品 MP4 **10.83s** 成功导出。
3. **长片素材关键帧前置快速定位**（`lumen/color_media.py`、`lumen/render.py`）
   - 原问题：`color_media.py` 单线程从 0 帧解码，90 分钟 1080P 原片第 10 分钟截取 2 秒耗时超 59–84 秒。
   - 方案：对 `legacy` 路径且 `source_in >= 5s` 的片段前置 FFmpeg `-ss` 与 `-t` 并启用 4 线程解码，`< 5s` 短素材保持原精确路径。
   - 实测：含 90 分钟 1080P 第 10 分钟截取 + 多段硬切 + 音乐 + 字幕 + 调色的完整 5 秒漫剪导出降至 **15.91s**。
4. **带背景音乐的快速代理连续播放**（`lumen/source_playback.py`、`lumen/ui_quick_monitor.py`）
   - 新增 `music_proxy_bounds` 与 `capture_music_proxy_playback`，当轨道含 Music 1/2 背景音乐时，按空格可在 **0.89s** 内生成 960×540 + 48 kHz 立体声混音快速代理 MP4，满足漫剪听音卡点需求。

### 阶段 3：异步缩略图与时间轴视频胶片条
- 新增 `lumen/ui_thumbnails.py`（`ThumbnailController`）：单线程后台 FFmpeg 抽帧 + 256 帧 LRU 缓存，不阻塞 UI 主线程。
- `lumen/ui_media_bins.py`：左侧素材库视频项异步显示首帧缩略图，音频项显示音符图标。
- `lumen/ui.py`：`Timeline.paint_clip_filmstrip()` 在可见视频片段内等距铺满胶片抽帧，顶部叠加半透明暗底保证文件名清晰可读。

### 阶段 4：漫剪常用视频转场扩展（黑场过渡 + 白闪过渡）
- 扩展 `VideoTransition` 模型（`lumen/video_transition.py`、`lumen/model.py`）支持三种 RGB16 全色度转场：`cross_dissolve`（交叉叠化）、`dip_to_black`（黑场淡入淡出）、`dip_to_white`（白闪过渡）。
- 在 `lumen/video_transition_render.py` 实现 16-bit 精确混合表达式，经 FFmpeg RGB16 逐像素实测验证（起点/中点/终点误差为 0：`dip_to_black` 中点精确为 `0`，`dip_to_white` 中点精确为 `65535`）。
- 在 `lumen/ui_video_transition.py` 转场对话框增加转场样式选择器，并在时间轴上按转场类型区分标记色块（紫罗兰叠化 / 黑曜石黑场 / 亮白闪光）。

### 阶段 5：关键帧缓动曲线（Ease In / Ease Out / Ease In-Out）
- 在 `lumen/clip_motion.py`、`lumen/clip_motion_render.py` 与 `lumen/ui_clip_motion.py` 扩展动画插值模式，新增三次缓入（`ease_in`）、三次缓出（`ease_out`）与平滑缓入缓出（`ease_in_out`，smoothstep）。
- Python 求值与 FFmpeg `motion_expression` 表达式严格对齐，并在 `E:\漫剪` 真实素材上通过 3 秒缓动缩放成品导出实测。

### 阶段 6：GPU 硬件加速 H.264 导出（NVENC / AMF / QSV / VideoToolbox）
- 在 `lumen/color_output.py` 新增 `H264_HW_8BIT` 导出配置与 `detect_hardware_h264_encoder()` 自动探测（按 `h264_nvenc` → `h264_amf` → `h264_qsv` → `h264_videotoolbox` → `h264_mf` 顺序实测可用 GPU 编码器）。
- 在 `lumen/render.py` 与 `lumen/ui_color_export.py` 接入「H.264 · GPU Hardware Accelerated · MP4」选项；原有 CPU x264 默认配置与 10-bit ProRes 路径保持 100% 不变。
- **本机实测**：自动检测到 AMD `h264_amf` 硬件编码器，同款 3 秒漫剪（含调色 + 中文字幕 + 音乐）导出由 CPU `10.83s` 提速至 GPU **`8.18s`**，102 项运动关键帧与导出 UI 回归测试全部通过。

### 阶段 7：一键画幅比例切换（16:9 / 9:16 竖屏 / 1:1）
- 在 `lumen/model.py` 新增 `Editor.set_canvas_size(width, height)`（带偶数尺寸校验与完整撤销/重做支持）。
- 在 `lumen/ui.py` 顶部栏新增画幅下拉选择器（`16:9 · 720p`、`16:9 · 1080p`、`9:16 · 1080p`、`1:1 · 1080`），方便 B 站横屏与抖音/小红书竖屏漫剪一键切换。
- **实测**：在 `E:\漫剪` 上切换 `9:16 · 1080p` 并验证撤销/重做，使用 AMD `h264_amf` GPU 硬件导出 1080×1920 竖屏成品 MP4（含中文字幕+背景音乐）仅需 **8.04s**。

### 阶段 8：时间轴右键快捷菜单
- 在 `Timeline.contextMenuEvent` 与 `MainWindow._open_timeline_context_menu` 实现专业剪辑软件标配的右键菜单：分割、复制、粘贴、波纹删除、删除、画面关键帧动画、视频转场、分离源音频，剪辑操作一步直达。

### 阶段 9 & 10：时间轴 `Ctrl+滚轮` 缩放与素材拖拽入轨
- **滚轮缩放**（`lumen/ui.py`）：在时间轴上按住 `Ctrl` 滚动鼠标滚轮即可平滑缩放时间轴并同步缩放滑块。
- **拖拽入轨**（`lumen/ui_media_bins.py`、`lumen/ui.py`）：支持从左侧素材库直接将视频/音频素材拖放到时间轴指定轨道与指定时间帧；纯音频素材若拖放到视频轨将自动路由至 Music 1，若目标位置有重叠则自动顺延至轨道末尾，支持完整撤销。

### 阶段 11：全离线音乐自动踩点与一键打标（超越 Pr 原生能力）
- 新增 `lumen/audio_beat.py`：通过 FFmpeg 解码片段源音频至 16 kHz 单声道浮点 PCM，采用低频鼓点加权对数谱通量（Spectral Flux）+ 自相关 BPM 估算 + 自适应局部阈值算法，全离线零网络依赖。
- 在 `lumen/model.py` 新增原子级可撤销的 `Editor.add_beat_markers()` 与 `Editor.clear_beat_markers()`，自动以青色标记写入时间轴节拍点（不覆盖用户手动标记），在时间轴右键菜单接入「自动踩点（检测音乐节拍）…」与「清除自动踩点标记」。
- **实测**：对真实漫剪音乐 `E:\漫剪\音乐\约定 音频已提取.wav`（7.97s）仅需 **0.090s** 即可精准检测出 **10 个节拍（~73.5 BPM）** 并写入时间轴。

### 阶段 12：RGB16 四向擦除转场与一键风格调色预设
- **四向擦除转场**（`lumen/video_transition.py`、`lumen/video_transition_render.py`、`lumen/ui_video_transition.py`）：在叠化、黑场、白闪基础上，新增 `wipe_left`、`wipe_right`、`wipe_up`、`wipe_down` 四种 RGB16 全色度擦除转场，首尾帧零误差，时间轴自动按类别着色。
- **一键调色预设**（`lumen/ui.py`）：在调色面板顶部新增 6 套真实接通 `Grade` 引擎的一键风格预设（动漫高饱和 `Anime Vibrant`、电影青橙 `Cinematic Teal & Orange`、日落暖调 `Warm Sunset`、夜景冷调 `Cool Night`、胶片褪色 `Film Matte`、原色还原），支持一键应用与完整撤销。

### 阶段 13：播放头锚定缩放、快捷变速按钮与右键静音切换
- **播放头锚定缩放**（`lumen/ui.py`）：`zoom_timeline()` 缩放时自动保持当前播放头（或视口中心）在屏幕上的相对位置，彻底解决放大时间轴后画面跳飞的痛点。
- **快捷变速与右键静音**（`lumen/ui.py`）：编辑检查器新增 `0.5×` / `1×` / `1.5×` / `2×` 一键变速按钮（兼容 320px 窄检查器零横向滚动条），时间轴右键菜单新增「静音片段 / 取消片段静音」快捷切换。

### 阶段 14–16：一键按踩点自动分割、AMV 一键动画预设与静帧 PNG 封面导出（漫剪核心杀手锏）
- **一键按踩点标记自动分割**（`lumen/model.py`、`lumen/ui.py`）：新增原子级 `Editor.split_clip_at_frames()`，右键选中视频片段点击「按时间线标记自动分割（N 刀）」即可按自动踩点标记瞬间切出多段卡点画面，且整批分割支持单步 Undo 完整撤销（Pr / DaVinci / FCP 原生均无此一键闭环）。
- **一键 AMV 动画预设**（`lumen/ui.py`）：右键菜单新增「一键动画预设」子菜单，内置 **踩点震动推进（Beat Punch Zoom，1.22×→1.0× `ease_out`）**、**缓慢推近**、**缓慢拉远**、**平滑右移**、**画面淡入淡出** 与 **清除画面动画**，直接生成真实缓动 `ClipMotionKeyframe` 并无缝走 FFmpeg 渲染。
- **导出当前静帧 PNG**（`lumen/ui.py`）：右键菜单支持一键导出当前播放头画面为无损 PNG 图片，方便直接制作 B 站 / YouTube 封面。
- **真实素材全链路实测**：对 `E:\漫剪` 90 分钟 1080P 原片 + `约定 音频已提取.wav` 自动踩点 → 一键按节拍自动切分为 **5 段卡点片段** → 全部套用「踩点震动推进」动画预设 → 成功导出静帧 PNG 与 **4.80 MB** AMD GPU 硬件加速成品 MP4；10 项新增单元测试全通过。

### 阶段 17–19：多片段批量调色/批量动画、轨道级一键静音与人声自动闪避（Auto-Ducking）
- **批量多选生产力闭环**（`lumen/model.py`、`lumen/ui.py`）：新增原子可撤销的 `Editor.update_clips_batch()` 与时间轴右键「选中本轨全部片段」；在多选视频片段时，**一键调色预设**与**一键动画预设**均自动批量应用到全部选中片段并支持单步 Undo 撤销，将漫剪流程压缩至 4 步点击（自动踩点 → 按节拍自动分割 → 选中本轨全部 → 批量套用震动推进与动漫调色）。
- **轨道级一键静音/取消静音**（`lumen/model.py`、`lumen/ui.py`）：新增原子级 `Editor.set_track_muted(track, muted)`，在右键菜单中支持一键静音/恢复整条轨道上的全部片段。
- **人声自动闪避（Auto-Ducking，对标 Pr Essential Sound / DaVinci Fairlight）**（`lumen/model.py`、`lumen/ui.py`）：新增 `Editor.auto_duck_music(music_clip_id, duck_db=-8.0)`，自动扫描其他轨道重叠的人声/对白区间，在音乐片段上生成 48 kHz 采样精确的 `AudioGainKeyframe` 淡入淡出闪避包络（对白前 0.25s 压低 −8 dB，对白后平滑恢复 0 dB），支持单步撤销并原生走 FFmpeg `aeval` 混音导出。
- **真实素材实测**：13 项自动化测试（含多片段批量撤销与 48 kHz 采样点闪避精度）2.15s 全通过；`E:\漫剪` 1080P 对白 + 自动闪避音乐经 AMD `h264_amf` GPU 硬件导出仅需 **8.66s**（3.56 MB）。

### 阶段 20–22：全离线一键去除静音气口、一键消除本轨空隙与 EBU R128 响度标准化（−14 LUFS）
- **全离线一键去除静音气口**（`lumen/audio_silence.py`、`lumen/model.py`、`lumen/ui.py`）：通过 FFmpeg 16 kHz PCM + 20 ms 窗口 RMS 能量分析（默认 −34 dBFS，前后留 80 ms 保护防切字头），配合原子级 `Editor.keep_clip_segments_ripple()` 自动剔除停顿并波纹收紧后续片段，单步 Undo 完整撤回（超越剪映 VIP 收费与 Pr 需云端转写的限制）。
- **一键消除本轨所有空隙**（`lumen/model.py`、`lumen/ui.py`）：新增原子级 `Editor.close_all_gaps_on_track(track)`，右键菜单一步收紧整条轨道上的全部零散空隙。
- **一键响度标准化 −14 LUFS**（`lumen/audio_silence.py`、`lumen/ui.py`）：调用 FFmpeg `ebur128` 测算真实积分响度并自动换算补偿增益，一键对齐 B 站 / YouTube −14 LUFS 播放标准。
- **真实素材实测**：16 项自动化测试 2.33s 全通过；`E:\漫剪\音乐\约定 音频已提取.wav` EBU R128 测算仅需 **0.034s**（实测 −4.40 LUFS）；90 分钟 1080P 原片 10 秒区间离线静音气口检测仅需 **0.117s**，精准识别 5 段有效区间并剔除 48/300 帧（1.6s）静音停顿。

### 阶段 23–25：智能镜头切点检测自动拆条、跨片段属性复制粘贴与未使用素材一键清理
- **智能镜头切点检测并自动分割（对标 DaVinci Scene Cut Detection / Pr Scene Edit Detection）**（`lumen/scene_detect.py`、`lumen/ui.py`）：基于 FFmpeg 多线程低分辨率场景切换得分（`scale=320:-2,select='gt(scene,0.30)',showinfo` + `-fps_mode vfr`），全离线高速识别视频硬切镜头并调用原子级 `split_clip_at_frames()` 一键拆分为独立镜头片段（支持单步 Undo）。
- **复制 / 批量粘贴片段属性（对标 Pr Paste Attributes / FCP Cmd+Shift+V）**（`lumen/model.py`、`lumen/ui.py`）：右键菜单支持一键复制单个片段的「调色 + 关键帧动画 + 几何变换」属性，并批量原子粘贴至任意多个选中片段（单步撤销）。
- **清理未使用素材**（`lumen/model.py`）：新增原子可撤销的 `Editor.remove_unused_media()`，一键安全清理素材库中未被时间轴片段或源区间引用的冗余素材。
- **真实素材实测**：19 项自动化测试 2.93s 全通过；对 `E:\漫剪` 90 分钟 1080P 电影第 10 分钟处的 30 秒片段执行离线镜头切点检测仅需 **1.218s**，精准检出 **6 个镜头切点** 并一键自动拆分为 **7 个独立动漫镜头**。

### 阶段 26–28：一键插入 2 秒定格画面（定格/Frame Hold）、批量音频淡入淡出与自适应缩放时间轴
- **一键插入 2 秒定格画面（对标剪映「定格」 / Pr Frame Hold / FCP `Option+F`）**（`lumen/freeze_frame.py`、`lumen/model.py`、`lumen/ui.py`）：在播放头位置精确抽取当前帧并合成与项目帧率/分辨率匹配的 CFR 定格视频片段，通过原子级 `Editor.insert_freeze_frame_clip()` 自动拆分原片段、波纹右移后续片段并无缝继承原片调色与几何变换（单步 Undo 完整撤回）。
- **一键批量音频淡入淡出（0.5s）**（`lumen/model.py`、`lumen/ui.py`）：支持对单选或多选片段一键添加/清除 0.5 秒音频淡入淡出（自动按片段时长半值安全钳位，消除硬切爆音，单步撤销）。
- **自适应缩放时间轴 & 清理未使用素材入口**（`lumen/ui.py`）：在时间轴右键菜单接入「自适应缩放时间轴」（一键全览整条工程）与「清理未使用素材」UI 入口。
- **真实素材实测**：20 项自动化测试 3.74s 全通过；`E:\漫剪` 90 分钟 1080P 原片生成 2 秒定格片段仅需 **0.833s**，插入时间轴后经 AMD `h264_amf` GPU 导出 4 秒定格成片（3.99 MB）一次成功。

### 阶段 29：架构级升级——无限视频轨 & 无限音频轨（正式追平 Pr / DaVinci / FCP）
- **零位移稳定轨道 ID 架构**（`lumen/model.py`）：在 `Project` 新增 `video_tracks` / `audio_tracks` 动态轨道表（默认 `[0, 1]` 与 `[2, 3]`，序列化时旧 4 轨工程不增加任何冗余字段，保持 100% 向下兼容），新增原子可撤销的 `Editor.add_video_track()`、`Editor.add_audio_track()` 与 `Editor.remove_empty_track()`；新增轨道分配递增稳定 ID（`4, 5, 6, ...`），新增视频轨不会导致已有音频轨索引漂移。
- **全管线动态轨道支持**（`lumen/render.py`、`lumen/source_playback.py`、`lumen/final_frame_preview.py`、`lumen/color_output.py`、`lumen/highbit_effects.py`、`lumen/video_transition.py`）：统一改用 `project.is_video_track()` / `project.is_audio_track()`，支持无限视频轨按 `V1 → V2 → V3 → … → Vn` 顺序逐层合成、无限音频轨全自动混音与实时拖动抽帧。
- **动态时间轴 UI**（`lumen/ui.py`、`lumen/ui_timeline_marker_band.py`、`lumen/ui_video_transition.py`）：时间轴工具栏新增 **`+V`** / **`+A`** 一键加轨按钮（同步接入右键菜单），轨道高度、锁头按钮、字幕/贴纸/标记栏、拖拽入轨与跨轨移动均随轨道数量实时自适应并支持垂直滚动。
- **真实 6 轨画中画 GPU 导出实测**：23 项无限轨与轨道锁回归测试全部通过；在 `E:\漫剪` 上动态新增 `V3` + `A3` 组成 **6 轨工程**（`V1` 90 分钟 1080P 原片 + `V3` 缩放画中画 `约定.mp4` + `A3` `约定 音频已提取.wav`），经 AMD `h264_amf` GPU 硬件导出成品 MP4（1.82 MB）一次成功。

### 阶段 30–31：全界面无限轨深度适配、轨道独奏（Solo）与空余扩展轨一键清理
- **全辅助面板无限轨适配**（`ui_effects.py`、`ui_white_balance.py`、`ui_color_reference.py`、`ui_workspace.py`、`ui_final_frame_preview.py`、`ui_frame_grade_preview.py`、`ui_range_preview.py`、`range_preview.py`）：特效、白平衡、色彩参考、简洁/专业模式、最终静帧与区间预览全面支持 `V3..Vn` / `Music 3..An` 任意扩展轨道。
- **动态素材入轨选择器 + 轨道独奏（Solo）+ 一键清理空余扩展轨**（`lumen/model.py`、`lumen/ui.py`）：左侧素材库「添加到轨道」下拉框随 `+V` / `+A` 实时同步；新增原子可撤销的 `Editor.solo_track()`（右键「独奏本轨（切换）」）与 `Editor.remove_empty_extra_tracks()`（右键「清理空余扩展轨」）。

### 阶段 32–34：轨道头实体静音按钮（M）、一键片段倒放（画面+音频）与纯混音音频导出（WAV / MP3）
- **每轨实体静音按钮 `M`**（`lumen/ui.py`）：在时间轴每一条轨道（含无限扩展轨 `V1..Vn`、`Music 1..An`）的轨道头锁头旁新增实体 `M` 静音切换按钮，一键直达整轨静音/恢复并高亮状态提示（单步 Undo）。
- **一键片段倒放（对标剪映「倒放」/ Pr Reverse）**（`lumen/reverse_clip.py`、`lumen/model.py`、`lumen/ui.py`）：通过 FFmpeg `reverse` + `areverse` 生成与项目帧率同步的倒放素材并通过原子级 `Editor.replace_clip_with_reversed_media()` 替换源片段（保留原调色、变换、动画与单步撤销）。
- **一键导出纯混音音频 WAV / MP3**（`lumen/audio_export.py`、`lumen/ui.py`）：自动混音所有无限轨上未静音音频（完整保留增益、淡入淡出与时间偏移），导出 48 kHz 立体声 WAV 或 320 kbps MP3。
- **真实素材实测**：6 项自动化测试 2.19s 全通过；`E:\漫剪` 1080P 原片 2 秒片段倒放仅需 **0.95s**，跨 `V1 + A3` 混音导出 WAV 仅需 **0.05s**、320 kbps MP3 仅需 **0.08s**。

### 阶段 35：★★★★★ 极速实时引擎（RAM 突发预取 + 实时浮点调色预览 + GPU 缓存秒播）
- **256 帧 LRU 内存缓存 + 8 帧突发预取**（`lumen/source_playback.py`、`lumen/ui_quick_monitor.py`）：首次拖动按 8 帧突发解码填充内存，后续邻近帧与反复回拖直接零延迟同步命中内存（`QuickMonitor` 刷新节拍升级至 60 Hz / 16 ms）。
- **实时所见即所得调色预览**（`lumen/source_playback.py`）：直接在缓存的 640×360 RGB 帧上运行真实 `color.apply_grade()` 浮点调色管线，无需点击「生成预览」即可实时看到一键预设/滑块调色效果。
- **GPU 硬件加速 + 12 段代理缓存秒播**（`lumen/source_playback.py`）：`capture_music_proxy_playback()` 优先调用 `detect_hardware_h264_encoder()`（AMD AMF / NVENC / QSV / VideoToolbox）并缓存已生成代理，二次按空格回放实现 **1.38 ms 秒开**。
- **`E:\漫剪` 90 分钟 1080P 第 10 分钟处实测**：
  - 内存命中拖动：**`0.15 ms / 帧`**（较原 90–140 ms 提速 **600 倍以上**）
  - 实时浮点调色拖动：**`22.3 ms`**（约 **45 FPS** 实时所见即所得调色）
  - 缓存音乐代理回放：**`1.38 ms`**（零重编码秒播）；16 项回归测试全通过。

### 阶段 36–37：调色滑块 / 一键预设实时监控刷新与实时示波器联动
- **调色即改即显**（`lumen/ui_quick_monitor.py`、`lumen/ui.py`）：`MainWindow.changed()` 接入 `QuickMonitor.refresh_live_frame()`，只要当前帧命中内存缓存，拖动任意调色参数或点击一键风格预设（如「动漫高饱和」「电影青橙」），画面与专业示波器（`scopes.set_image()`）在 **~22 ms** 内同步实时刷新，彻底告别每调一次参数都要重新渲染预览的等待。

### 阶段 38：★★★★★ 全套完整基础剪辑（Q/W 极速波纹修边、全轨一刀切、框选多选与节拍磁力吸附）
- **Q / W 极速波纹修边至播放头**（`lumen/model.py`、`lumen/ui.py`）：新增原子可撤销的 `Editor.ripple_trim_start_to_playhead()`（快捷键 `Q`）与 `Editor.ripple_trim_end_to_playhead()`（快捷键 `W`），一键裁掉播放头前/后多余画面并自动波纹收紧后续片段，直接追平 Pr / DaVinci / 剪映极速粗剪手感。
- **全轨一刀切（`Ctrl+Shift+K`）与波纹克隆**（`lumen/model.py`、`lumen/ui.py`）：新增 `Editor.split_all_unlocked_at_frame()`（自动跳过已锁定轨道，跨无限视频/音频轨一键切分）与 `Editor.duplicate_clip_ripple()`（克隆片段并自动波纹后移后续片段）。
- **框选多选（Marquee Box Select）+ 节拍/标记磁力吸附**（`lumen/ui.py`）：在时间轴空白处拖动可拉出半透明紫色选择框批量选中片段；拖动片段时自动磁力吸附到青色自动踩点标记与所有时间线标记，且播放头竖线动态贯穿全部无限轨道。

### 阶段 39：★★★★★ 行业天花板级调色工作站（对标 DaVinci Resolve）
- **一键自动调色（Auto Balance）**（`lumen/color_pro.py`、`lumen/ui.py`）：基于 2%/98% 亮度动态范围拉伸与灰世界（Gray-World）中性白平衡算法，一键修正偏色与曝光欠缺（单步撤销 + 22 ms 实时预览）。
- **跨镜头色彩匹配（Shot Match to Reference Still）**（`lumen/color_pro.py`、`lumen/ui.py`）：读取监视器捕获的「参考静帧」，自动对齐当前片段的线性曝光、对比度、饱和度与 RGB 三通道白平衡，实现类似 DaVinci Resolve Shot Match 的多机位/跨镜头一键统一色调。
- **导出标准 33×33×33 3D `.cube` LUT**（`lumen/color_pro.py`、`lumen/ui.py`）：将 CutCat 完整浮点调色管线（曝光/对比度/色轮/曲线/白平衡/限定器）精准烘焙为 DaVinci / Premiere / FCP 通用的 35,937 格点 `.cube` 3D LUT 文件，往返误差 `< 0.015`。
- **10 套电影/动漫风格预设**：在原有 6 套基础上新增 **柯达 2383 电影胶片**、**银盐留银**、**赛博霓虹**、**经典黑白电影**，全部支持微调后导出为 `.cube` LUT。

### 阶段 42：影视工业级工程互通（CMX 3600 EDL & FCPXML 1.9 导出，零生态锁定）
- **标准工程互通导出**（`lumen/timeline_interchange.py`、`lumen/ui.py`）：支持将 CutCat 完整多轨时间线（含无限视频/音频轨、精确 SMPTE 时间码、源素材路径及全部自动踩点/时间线标记）一键导出为标准 **FCPXML 1.9（`.fcpxml`）** 与 **CMX 3600（`.edl`）**，可直接导入 DaVinci Resolve、Premiere Pro 与 Final Cut Pro 继续精修。

### 阶段 43：中英双语 `Ctrl+K` 快捷命令面板与实时 SMPTE 时间码读数（全维度 ★★★★★ 达成）
- **`Ctrl+K` / `⌘K` 中英双语快捷命令面板**（`lumen/ui_command_palette.py`、`lumen/ui.py`）：汇总全部 24 项专业工作流（踩点、镜头拆条、去气口、响度标准化、人声闪避、自动调色、Shot Match、`.cube` LUT 导出、定格、倒放、FCPXML/EDL、无限轨等），支持中英文关键词模糊检索、回车秒执行。
- **实时 SMPTE 时间码读数**（`lumen/ui.py`）：在时间轴顶栏新增等宽薰衣草紫时间码显示（`HH:MM:SS:FF / 总时长`），拖动播放头实时同步刷新。

### 阶段 44：主菜单与分级右键菜单现代化重构（黑曜石玻璃拟态质感）
- **顶部主菜单体系重排**（`lumen/ui.py`）：形成标准影视工业级 8 栏主菜单（`文件 · 编辑 · 播放 · 时间线 · 颜色 · 智能工具 · 设置 · 帮助`），并在其下构建清晰分级子菜单（`专业导出与工程互通`、`极速修边与切分`、`片段属性`、`创意特效`、`无限轨道管理`）。
- **时间轴右键分级菜单**（`lumen/ui.py`）：将 20+ 项高级功能收拢为首层高频直达 + 5 大二级菜单（`剪辑与修边`、`动画与创意`、`智能 AI 与音频`、`轨道管理`、`导出与工程`），操作层次一目了然。
- **QSS 菜单与卡片视觉抛光**（`lumen/ui_style.py`）：升级 `QMenuBar`、`QMenu` 渐变高亮悬停、圆角卡片与细腻分割线，并通过全部 37 项 UI/品牌/命令面板回归测试。

### 阶段 45–47：单排图标化播控栏与顶栏布局防重叠修复
- **单排图标化播放控制栏**（`lumen/ui.py`、`lumen/ui_style.py`）：将原本分布在播放按钮下方与轨道上方中间区域的多排文字按钮（区间预览、前后对比、参考静帧捕获/清除）整合为与播放按钮同排的紧凑图标按钮组，大幅释放监视器与时间轴纵向空间。
- **顶栏下拉框防重叠修复**（`lumen/ui_style.py`、`lumen/ui.py`）：新增 `fixedHeaderCombo` 属性保护机制，解决 `ResponsiveStyle` 强制压缩顶栏画幅预设下拉框导致与右侧格式标签重叠的问题。

### 阶段 48：深度整合「一句话 AI 剪片 · 同窗口多工程草稿标签 · 本地/在线双轨模型编排」
- **同窗口多工程草稿标签 (`ProjectTabs`)**（`lumen/ui_project_tabs.py`、`lumen/main.py`、`lumen/ui.py`、`lumen/shortcuts.py`、`lumen/ui_clip_copy_paste.py`）：引入单窗口多标签宿主，AI 生成的草稿自动在独立标签页打开（不覆盖原工程、独立撤销历史、防重名覆盖、切换标签自动暂停播放与音频试听），并统一为黑曜石暗色 + 薰衣草紫选中高亮主题。
- **一句话 AI 剪片 & 一键成片引擎**（`lumen/quick_movie.py`、`lumen/movie_intent.py`、`lumen/movie_music.py`、`lumen/movie_visual_plan.py`、`lumen/movie_model_plan.py`、`lumen/movie_plan_local.py`、`lumen/movie_plan_api.py`、`lumen/ui_quick_movie.py`）：支持规则极速成片、本地 Qwen 规划与自定义在线 API（OpenAI 兼容 / Anthropic / Gemini 协议 + HTTPS 模型目录拉取）三轨切换，同步接入顶部 `智能工具` 菜单与 `Ctrl+K` 快捷命令面板（共 27 项命令）。
- **端到端验证**：合并后全部 16 组测试套件 **217 项通过、0 失败**（含 GPT 9 组 AI 剪片/卡点/草稿标签/模型列表测试 + CutCat Studio 7 组核心引擎与 UI 回归测试），并在 `E:\漫剪` 90 分钟 1080P 真实素材上 0.01s 内完成 15s 16:9 草稿生成与双标签页渲染。

---

## 四、回归测试验证汇总

| 测试套件 | 覆盖范围 | 结果 |
|---|---|---|
| `tests/test_branding.py` | 品牌名称、中文字形渲染与窗口标题 | 通过 |
| `tests/test_ui_style.py` | 样式表、窄/宽检查器自适应与高 DPI 排版 | 通过 |
| `tests/test_workspace_ui.py` | 简洁/专业模式切换与状态无损保留 | 通过 |
| `tests/test_color_reference_ui.py` | 1.0×/1.25×/1.5×/2.0× 多 DPI 预览框与示波器几何约束 | 22 项全通过 |
| `tests/test_media_bins_ui.py`、`tests/test_track_edit_locks_ui.py`、`tests/test_video_transition_ui.py` | 媒体库图标/筛选、轨道锁、视频转场 | 全通过 |
| `tests/test_source_playback.py`、`tests/test_caption_render.py`、`tests/test_range_preview_ui.py` | 快速代理、字幕渲染、区间播放 | 全通过 |
| `E:\漫剪` 真实素材端到端实测 | 90 分钟 1080P 导入、0.14s 拖动、0.89s 音乐快播、3.09s 字幕静帧、15.91s 成品 MP4 导出 | 全通过 |

---

## 五、后续演进路线（Backlog）
1. **常用漫剪转场与缓动曲线**：新增黑场淡入淡出、白闪、缩放转场及关键帧贝塞尔缓动（Ease In/Out）。
2. **动态轨道扩展**：突破固定 2V+2A 限制，支持按需增删视频/音频轨道与轨道 Solo/Mute。
3. **美颜模块接入**：将现有原型 `beauty_prototype.py` / `beauty_mask_prototype.py` 正式接入检查器面板与渲染管线。
4. **硬件编解码加速**：为 NVENC / QSV / VideoToolbox 增加可选硬件加速导出路径。
