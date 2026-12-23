# CutCat 本地开发手册

## 代码位置

主开发目录是 `G:/CutCat-native-test/CutCat-Studio-R72`。

项目使用 Python 3.12 和虚拟环境 `G:/CutCat-native-test/.venv`。

## 基本环境

```powershell
$env:LUMEN_TEST_CJK_FONT_DIR='G:\CutCat-native-test\cache\noto-cjk'
$env:QT_QPA_PLATFORM='offscreen'
$py='G:\CutCat-native-test\.venv\Scripts\python.exe'
```

## 日常检查

```powershell
& $py -m compileall -q lumen scripts tests
git diff --check
git status --short --branch
```

## 定向回归

字幕、恢复、静态窗口：

```powershell
& $py -m pytest -q tests/test_caption_layout_render.py tests/test_project_recovery.py tests/test_static_window_ui.py
```

新增 P0 能力：

```powershell
& $py -m pytest -q `
  tests/test_quick_monitor.py `
  tests/test_mixer.py `
  tests/test_face_tracking.py `
  tests/test_face_tracking_bindings.py `
  tests/test_foreground_matting.py `
  tests/test_proxy_media.py `
  tests/test_update_checker.py
```

素材库与视觉特效：

```powershell
& $py -m pytest -q `
  tests/test_sound_assets.py `
  tests/test_sound_library.py `
  tests/test_sticker_assets.py `
  tests/test_extended_assets.py `
  tests/test_effects_sounds_text_ae.py `
  tests/test_chroma_beauty_effects.py
```

菜单与本地化：

```powershell
& $py -m pytest -q tests/test_i18n_coverage.py tests/test_command_catalog_contract.py
```

## 完整回归

项目自带有界 runner。它会精确收集测试节点，分 shard 执行并保存 receipt。

```powershell
& $py scripts/run_bounded_tests.py `
  --output build/test-shards `
  --workers 2 `
  --target-nodes 200 `
  --collection-timeout 180 `
  --shard-timeout 900 `
  --suite-timeout 3600 `
  -- tests
```

如果输出目录已存在，需要换一个新目录。runner 遇到失败 shard 会停止后续 shard，这是设计行为，不要把未启动 shard 计入通过数。

## Windows 打包

```powershell
& $py scripts/build_app.py
& $py scripts/archive_native.py --dist dist --extract-to build/archived-package
```

native smoke：

```powershell
& $py scripts/run_native_smoke.py `
  --executable build/archived-package/LumenEdit-Draft/LumenEdit-Draft.exe `
  --archive dist/LumenEdit-Draft-Windows.zip `
  --output $env:TEMP/cutcat-smoke-out `
  --diagnostics $env:TEMP/cutcat-smoke-diag `
  --timeout 600
```

输出必须包含 `success: true`、`returncode: 0` 和 `frozen: true`。

## 测试素材

用户提供的素材目录是 `G:/妮妮/`。

- 视频在 `G:/妮妮/影片/`
- 成片在 `G:/妮妮/成片/`
- 照片在 `G:/妮妮/照片/`
- DaVinci 工程在 `G:/妮妮/工程/`

视频主要是 3840×2160 H.264 MP4，常见帧率为 30000/1001。测试时优先选择短片，例如 `C9915.MP4`，避免把整组素材复制进仓库。

## 当前功能边界

### 已可验证

- 本地 SDR 剪辑、调色、字幕和音频
- 93 条基础音效与 16 条原创扩展音效，支持分类、搜索、试听和插入
- 9 个稳定贴纸与 7 个可选扩展贴纸，支持透明 PNG 和动画包校验
- 23 个视觉特效和 19 个视频转场，新增色调、黑白、锐化、饱和度和负片效果
- 连续有界代理播放
- 轨道基础增益和主输出增益
- YuNet 人脸轨迹基础
- 字幕逐帧人脸跟踪关键帧
- MODNet 人像 matte 计算与 `portrait_cutout` render effect
- 代理 identity 注册与 Attach/Detach 对话框
- GitHub Release 更新提醒

### 尚未闭环

- 透明 alpha 时间线和背景替换
- 完整透明 alpha 时间线和背景替换
- Media Bin 的所有代理策略与导出前原片确认仍需继续覆盖更多编码器
- Quick Monitor 在复杂合成下仍会出现代理窗口准备延迟
- 独立音频总线、EQ、压缩器和真实响度表
- 完整 GPU 实时 compositor

## 竞品差距

### 剪映 / CapCut

仍落后于自动抠像、对象跟踪、自动重构图、文本驱动剪辑、语音增强和模板生态。CutCat 已有本地字幕、调色、MCP Agent、自动闪避、动态转场和离线工程保护。

### DaVinci Resolve

仍落后于 Fairlight 级混音台、Magic Mask、Fusion 合成、完整代理管理、GPU 实时播放、HDR/OCIO 和多机位。CutCat 在工程数据保护、帧精确音画编辑和本地可审计链路更轻。

### Wink

仍落后于稠密人像网格、美体、彩妆贴图、发丝/牙齿/眼睛分割和质量修复模板。CutCat 当前的优势是可解释的本地美颜管线、YuNet 轻量检测和工程可撤销。

### Premiere Pro

仍落后于 Text-Based Editing、Speech-to-Text 工作流、代理管理、团队协作、Frame.io、插件生态和大规模交付队列。[Adobe Premiere Text-Based Editing](https://helpx.adobe.com/premiere/desktop/edit-projects/edit-video-using-text-based-editing/overview-of-text-based-editing.html)

### After Effects

仍落后于 Roto Brush、对象/摄像机跟踪、Graph Editor、表达式、3D 合成、Content-Aware Fill 和完整 AE 工程/插件兼容。[After Effects 动态跟踪](https://www.adobe.com/products/aftereffects/motion-tracking.html) [After Effects 功能](https://www.adobe.com/products/aftereffects/features.html)

### Final Cut Pro

仍落后于 Magnetic Mask、磁性时间线、多机位、对象跟踪、Motion/FxPlug 生态和成熟的原生代理媒体工作流。[Apple Final Cut Pro](https://www.apple.com/final-cut-pro/)

### OpenMotion

仍落后于参考视频重建、Motion.md、Brand Kit、Scene/Layer/Easing 级 Agent 工具、透明 WebM、HTML 动效和多 Agent skill 生态。[OpenMotion GitHub](https://github.com/nexu-io/openmotion) [OpenMotion 官方站](https://openmotion.design/)

## 开发原则

1. 不把 GrabCut 或椭圆遮罩称为 AI 抠像。
2. 不把临时 proxy 称为完整 proxy media workflow。
3. 预览和导出必须共用同一处理图。
4. AI 结果必须经过可撤销、可审查和 source fingerprint 校验。
5. 网络能力默认关闭，模型和更新检查都要有明确边界。
6. 每项功能先写纯模型测试，再接 UI，最后跑 native smoke。

## 音频素材库导入

音频素材库的实现与验证见 [音频素材库导入闭环](AUDIO_LIBRARY_IMPORT.zh-CN.md)。普通 Media Bin 仍只接受本地路径。用户明确点击音频导入后，才允许 HTTP(S) 直链与公开分享页解析、视频首条音频流提取和 FFprobe 自动探测。导入任务在后台运行，提交前统一检查当前工程会话，取消或过期结果不会写入项目。
