# CutCat 竞品差距审计

基线为 `v0.9.0-beta.4` 的源码能力。这里把“竞品有、CutCat 没有”与“CutCat 已有但体验仍不完整”分开记录。

## 结论摘要

CutCat 当前的优势是离线优先、工程数据保护、可审计的 FFmpeg 图像管线、精确帧边界和较完整的调色/字幕/音频模型。最影响用户感知的差距集中在四个地方。

1. 播放中仍以渲染缓存为主，缺少真正的实时合成播放。
2. 缺少对象跟踪和无绿幕人物抠像。
3. 音频已有增益、淡入淡出、响度分析、自动闪避入口和电平表，但还没有 Fairlight 级的轨道混音器、EQ、压缩器、降噪和人声分离闭环。
4. 关键帧已经分散存在于片段运动、音频增益、贴纸和限定器窗口，尚未形成统一的时间线关键帧编辑器与曲线编辑器。
5. 音效、贴纸和视觉特效需要持续扩充，当前已提供离线原创扩展包，仍没有剪映云端规模的模板生态。

## 已实现、无需重复建设

| 能力 | 当前证据 | 结论 |
| --- | --- | --- |
| 动态转场 | `video_transition.py` 与 `test_amv_transitions.py`，当前包含 19 种转场 | Gemini 的“缺少动态转场库”已经过时。需要补齐的是预设浏览、搜索、强度参数和实时预览体验 |
| 自动闪避 | `auto_duck_selected_music`、`audio_mix.py` 和相关测试 | Gemini 的“完全缺少音乐自动闪避”不准确。当前更大的差距是可视化侧链、阈值/释放参数和轨道级混音反馈 |
| 硬件编码 | `color_output.py` 探测 GPU H.264 编码器，导出菜单已有 GPU 配置 | 需要扩展编码器矩阵、失败回退提示和设备选择，不需要从零开始 |
| 片段运动关键帧 | `clip_motion.py`、`ui_clip_motion.py` | 已有局部关键帧和 cubic-bezier 数学，需要统一编辑入口 |
| 本地代理预览 | `source_playback.py`、`color_scopes.py` | 现有的是受控预览代理，不是用户可管理的代理媒体工作流 |
| AE 兼容方向 | `ae_plugins.py` 提供 native/native-equivalent/aerender 路径 | 当前是兼容桥和原生等效实现，不是完整 `.aep` 工程或 AE 插件宿主 |
| 离线素材库 | `sound_library.py`、`sticker_assets.py`、`ui_effects.py` | 93 条基础音效、16 条原创扩展音效、9 个稳定贴纸、7 个扩展贴纸、23 个视觉特效和 19 个转场可本地浏览。素材仍需继续增加风格化模板与商业级录音素材 |

## P0，打开软件五分钟内可感知

### P0-1 实时播放与图像合成

**当前状态**

已加入连续的有界实时代理路径。Quick Monitor 在无法使用原始 quick proxy 时，会自动把时间线拆成相邻短窗口并继续播放。应用仍不是完整 GPU 合成器，复杂效果仍会在窗口边界产生准备延迟。

**补齐办法**

先做“可控实时代理”而不是直接重写 GPU 合成器。

- 建立播放质量档位，Preview、Half、Quarter、Draft。
- 让代理帧与当前项目 revision、颜色模式、效果状态绑定。
- 播放头附近优先生成短窗口，后台继续填充。
- 统计每帧预算、丢帧数和缓存命中率。
- 后续再把最稳定的色彩、变换和贴纸节点迁移到 QRhi/OpenGL/Metal 后端。

**验收指标**

- 1080p 双视频轨 + 一条字幕在普通 Windows 机器上达到 30fps 代理播放。
- 任何效果变化都不能显示旧 revision 的帧。
- 预览代理与最终导出保留可追溯的差异说明。

### P0-2 音频混音台

**当前状态**

已加入轨道混音台对话框、主输出增益、轨道 L/R 电平表和连续代理播放中的音频传递。缺少真实样本驱动的峰值/响度双标尺、EQ、压缩器、降噪和人声分离的连续工作流。

**补齐办法**

- 新建可停靠 Mixer 面板，每条音频轨有推子、峰值表、独奏、静音、声像和路由。
- 先实现 3 段参数 EQ 和软膝压缩器，参数进入项目 schema 并可撤销。
- 把自动闪避变成侧链面板，提供阈值、压低量、攻击和释放。
- 本地人声分离采用可选模型包，默认不下载、不联网。
- 把轨道电平和导出响度报告关联起来。

**验收指标**

- 播放、预览和导出使用同一个音频混音图。
- 电平表显示真实解码样本，而不是仅显示估算动画。
- 自动闪避的参数变化可在波形和电平表中验证。

### P0-3 人像与对象处理

**当前状态**

已加入 YuNet 跨帧人脸轨迹后端、确定性匹配、短暂丢脸容忍，以及贴纸和限定器窗口的关键帧转换函数。字幕目前只支持把轨迹中点烘焙成静态位置，尚未做字幕逐帧绑定。MODNet portrait matting 已接入 `portrait_cutout` 片段效果，预览和导出使用同一条后处理链。当前输出是黑底前景提取，还不是透明 alpha 轨道。

**补齐办法**

- 第一阶段做单人脸轨迹，输出框、关键点和置信度。
- 第二阶段把贴纸、字幕、模糊和调色窗口绑定到轨迹。
- 第三阶段加入人像分割和边缘修复，模型包由用户显式安装。
- 所有轨迹必须保存源文件 fingerprint、模型版本和失败帧，不能静默生成不可审计结果。

## P1，重度用户刚需

### P1-1 统一关键帧与曲线编辑器

**当前状态**

片段运动、音频增益、贴纸和限定器窗口各自有关键帧模型。AE 官方强调单点、双点、3D 跟踪与细粒度关键帧控制，CutCat 的缺口是统一入口和时间线可视化。

**补齐办法**

- 统一 `AnimatableProperty` 接口，支持 hold、linear、cubic-bezier。
- 时间线显示菱形关键帧、选择框、复制粘贴和批量移动。
- 曲线编辑器先覆盖位置、缩放、旋转、不透明度、音量和效果强度。
- 旧模型通过适配器接入，避免破坏现有项目 schema。

### P1-2 字幕与标题系统

**差距**

当前字幕渲染和 SRT 流程较完整，但多层标题、逐字高亮、背景气泡、渐变填充、阴影、描边和卡拉 OK 时间片段仍不完整。

**补齐办法**

- 把字幕从单一 captions 集合提升为可重叠的 Text Track。
- 增加 style preset、背景形状、阴影、渐变、逐字时间范围。
- 保留原始文本、SRT 和渲染文本三份可追溯数据。
- 先做静态样式和逐字高亮，再做模板系统。

### P1-3 代理媒体工作流

**当前状态**

已加入 source-identity 绑定的代理注册表，并加入代理媒体管理器对话框。它支持关联代理、解除代理、重载注册表和源文件变化失效。当前还没有把 Generate Proxy、代理切换和所有导出路径接入该注册表。

**补齐办法**

- Media Bin 增加 Generate Proxy、Attach Proxy、Detach Proxy、Relink Proxy。
- 代理 identity 绑定源文件 identity、分辨率、编码和音频策略。
- 项目保存代理状态但绝不把代理冒充原片。
- 导出前显示“使用原片”确认和代理缺失清单。

### P1-4 专业修剪与工程互通

**差距**

当前有分割、修剪、roll、slip、source insert/overwrite 和 FCPXML/EDL 方向，但还需要 J/K/L 穿梭、批量导出队列、代理切换、音画同步检查和更完整的 round-trip。

**补齐办法**

- 先补物理键盘状态机和可配置 shuttle 速度。
- 建立 Export Queue，显示预估大小、编码器、预计时长和取消边界。
- 继续扩充 FCPXML/EDL round-trip fixture，明确不支持项。

## P2，生态与长期工程能力

- Smart Bins、关键词、评分、收藏和跨项目媒体检索。
- 多机位同步和音频波形同步。
- OCIO、HDR 显示校准和更完整的色彩管理。
- FxPlug/AE 的更深层交换。保持 native-equivalent 与真正插件宿主的边界清晰。
- 设备级 GPU 编码矩阵、显存预算和稳定回退。
- 本地 LUT、转场、标题模板、音效和贴纸的离线包管理。
- 云同步与团队协作只应作为可选层，不能破坏离线优先和隐私边界。

## OpenMotion 对比

OpenMotion 的核心不是传统 NLE 轨道功能，而是“参考视频或产品 brief → AI 场景计划 → 可编辑 motion 场景 → MP4/WebM/HTML 输出”。它提供 Motion.md、品牌包、Agent/MCP 连接和面向动效的 HTML/CSS/JS 场景工作流。

CutCat 当前已经有本地 CutCat Agent、18 个 MCP 工具、语音到编辑、实时帧视觉、Gemini/OpenAI/DeepSeek/本地 Ollama 路由、Qwen 本地电影计划和可撤销工具调用。这些能力在确定性 NLE、离线项目保护、帧精确剪辑、调色和音频工程上更强。

CutCat 仍明显落后 OpenMotion 的地方如下。

| OpenMotion 能力 | CutCat 状态 | 补齐方向 |
| --- | --- | --- |
| 参考视频重建为场景计划 | 没有统一的镜头结构抽取和 reference-to-plan 工作流 | 增加镜头切分、节奏、转场、文本和音频节拍的可审计 scene plan |
| Motion.md | 没有兼容格式 | 设计版本化 Markdown/JSON 双格式，导入前生成 diff，导出保留源素材引用 |
| Brand Kit | 现有工程设置、贴纸、LUT 和声音库分散 | 建立品牌色、字体、Logo、片头片尾、音效和导出尺寸的离线 Brand Kit |
| Agent 驱动 motion scene | 当前 Agent 主要驱动 NLE 工具 | 增加 scene、layer、easing、beat 和 asset 工具，但所有写入仍必须经过 review/undo |
| MP4 + WebM + HTML | 目前重点是 MP4、PNG、音频和 FCPXML/EDL | 先补透明 WebM，再评估 HTML 场景导出 |
| 多 Agent / skill 生态 | 有 MCP 和内置 Agent，但没有 Motion.md skill 生态 | 复用现有 MCP 安全边界，增加 skill manifest 与离线模拟测试 |

因此 CutCat 不应宣称全面超过 OpenMotion。更合理的定位是，CutCat 在离线、帧精确、调色、音频、字幕和工程可审计性上形成差异化，在 OpenMotion 的场景生成和品牌化动效方向补齐互操作能力。

## 本轮已落地

- 加入 GitHub Release 更新提醒。启动后异步检查，不阻塞主线程，只读取公开 Release 元数据。
- Quick Monitor 已支持连续有界实时代理窗口，播放不再在第一个短区间结束后强制停下。
- Audio Mixer 已加入主输出增益和音频轨基础增益批量提交，保留一次撤销边界。
- YuNet 人像跟踪后端已加入，支持贴纸关键帧、限定器窗口关键帧和字幕中点定位转换。
- 代理媒体注册表已加入，源文件变化会使代理关联失效。
- Help 菜单加入“检查更新…”。
- 新版本以状态栏按钮提示，点击后打开 Release 页面。
- 当前版本来自 `lumen.branding.APP_VERSION`，更新检查支持预发布版本排序。
- 音效库新增 16 条双语程序化 CC0 扩展音效，保留原 40 条基础清单的内容哈希。
- 贴纸库新增 7 个 256×256 透明 PNG 扩展贴纸，点击“更多原创贴纸”后加载，默认 9 个稳定贴纸索引不变。
- 视觉特效新增 Sepia、Monochrome、Sharpen、Saturation boost 和 Negative 五种真实 FFmpeg 效果，加入 RGB8 渲染链与 ProRes 防护回归。
- 颜色参考窗口修复 wipe 裁剪边界和窄窗口标签分离，避免参考帧覆盖当前帧。

## 竞品资料

- [CapCut Desktop AI 功能](https://www.capcut.com/tools/desktop-ai-power)
- [CapCut Desktop 教程与音频能力](https://www.capcut.com/resource/capcut-desktop-tutorial)
- [DaVinci Resolve Fairlight 参考手册](https://documents.blackmagicdesign.com/UserManuals/DaVinci_Resolve_18_Reference_Manual.pdf)
- [Adobe After Effects 动态跟踪](https://www.adobe.com/products/aftereffects/motion-tracking.html)
- [Adobe After Effects 功能与 Graph Editor 方向](https://www.adobe.com/products/aftereffects/features.html)
- [Adobe After Effects Roto Brush](https://www.adobe.com/products/aftereffects/rotoscoping.html)
- [Adobe Premiere Pro Text-Based Editing](https://helpx.adobe.com/premiere/desktop/edit-projects/edit-video-using-text-based-editing/overview-of-text-based-editing.html)
- [Apple Final Cut Pro](https://www.apple.com/final-cut-pro/)
- [Meitu Wink 产品说明](https://www.meitu.com/en/media/439)

