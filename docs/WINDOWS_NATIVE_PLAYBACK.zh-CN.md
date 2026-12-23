# Windows 原片播放与验收

本文记录 2026 年 12 月 22 日的实现。公开发布仍以实际验收为准。既往各轮结果见 [4K 播放测试](UHD_PLAYBACK_QA.zh-CN.md)。竞品差距见 [功能验收清单](COMPETITIVE_ACCEPTANCE.zh-CN.md)。

## 原片解码

在播放菜单选择原始画布。带桥接组件的 Windows x64 构建可以直接使用 PySide6 6.8.3 已带的 FFmpeg 动态库。该路径只供监视器使用，不改写工程或导出设置。原片仍要通过时钟、文件身份、方向、色彩及视频格式检查。解码器使用软件或 D3D11VA，硬件不可用时可重试软件解码。没有桥接组件时仍可用外部 FFmpeg。普通包排除 PyAV。

- C 接口只接收本地 MOV/MP4 系列文件。单视频流、零起点的 H.264 和 HEVC，8 位或 10 位 4:2:0，视频采样时钟需与探测结果一致。时间戳异常或原片更换时拒绝输出。解码器与相机源各有自己的时钟，最多两个有效图层并预热下一切点。
- 硬件解码借助 [FFmpeg 硬件帧接口](https://ffmpeg.org/doxygen/7.1/hw_decode_8c-example.html)。转出的原始平面仍需从硬件表面回到主存，再作为 GL 纹理上传。分配独立 AVFrame 引用，让未展示的画面在解码器退出后仍可使用。取消标志和读取时限是协作式检查，驱动长时间不返回时无法保证硬中断。
- 支持 [GL_AMD_pinned_memory](https://registry.khronos.org/OpenGL/extensions/AMD/AMD_pinned_memory.txt) 的 Windows GL 设备可把回读缓冲交给显卡。按提交顺序等待 GL 栅栏，然后将同一缓冲交给 Qt。任何显示窗口和 NumPy 视图仍在使用的画面都不可覆盖。上限 8 个缓冲、256 MiB，最多 3 个未收尾传输。驱动不支持或不适用时走同步回读。另有原始平面预读、解码器、字体和显卡缓冲，这一上限不等于应用总占用。
- 运行时变量 `CUTCAT_PIN_PACK=0` 可关闭异步回读，`CUTCAT_DISABLE_QTAV=1` 可关闭进程内读流。开启前后都需要检查同一影片、同一切点的实际重绘。示波器在单独线程分析有界采样，清理旧播放任务时舍弃未完成结果。
- 美颜与无绿幕抠像同时开启时继续使用 512×512 MODNet。无几何变形时可在原始几何图上估算运动，同时处理肤色，再用美颜后的画面做分割。光流用上一有效位移初始化，回到原始分割锚帧取样，遮挡、快速变化或误差过大时重新推理。缩小模型输入和延长刷新周期的候选会牺牲边缘质量，未作为默认值。
- 短预览的慢读保护在同一个切段内使用一个备用读流。预热首部上限 48 MiB 和 4.5 秒。若主路与备用路同时无法提供当前帧，仍可能跳帧。增加缓冲无法修复磁盘完全失去响应。

## 本地构建

在 Windows x64、CPython 3.12 的项目环境准备 Zig 0.13.0 和 [FFmpeg 7.1.1 官方源码包](https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz)。脚本校验归档 SHA-256 后仅提取编译所需头文件。导入库只描述已带 DLL 的导出符号，不复制另一套 FFmpeg。构建不自动联网。

```powershell
$env:CUTCAT_QTAV_ZIG=(Resolve-Path $zigPath).Path
$env:CUTCAT_QTAV_HEADERS=(Resolve-Path $headerArchive).Path
python -B scripts/build_qtav.py --zig $env:CUTCAT_QTAV_ZIG --headers $env:CUTCAT_QTAV_HEADERS
$env:CUTCAT_USE_QTAV='1'
$env:QT_QPA_PLATFORM='windows'
python -B -m pytest tests/test_qtav_reader.py tests/test_gpu_readback.py tests/test_gpu_picture.py -q
python -B -m scripts.measure_uhd_monitor $project $report --sixty --full
```

`--sixty` 使用精确 60/1 fps 项目，`--double` 使用 60000/1001 fps。这两项互斥。只取 30000/1001 fps 的 4K 原片，同一时间线位置由两路不同片段叠加。每个项目帧重新求值画中画位置、比例和透明度，重复的原片采样无需重新解码。不能用此实验断言双路实拍 60 fps 解码吞吐。用 `--full` 同时核对原片大小、合成尺寸和实际回读尺寸。使用独立的输出文件名。按首末实际 Qt 绘制事件的时间差算平均值。另看实际绘制数、跳帧、P99、最大间隔、切点和音频欠载。没有测量显示器扫描或扬声器物理延迟。

在干净源码树保留上述两个编译变量后运行 `scripts/build_app.py`，会重建并打包桥接 DLL 与校验记录。仅开发态需要 `CUTCAT_USE_QTAV`。不设置编译变量时仍可构建无桥接组件的版本。解压版可设置 `CUTCAT_VERIFY_LIVE=1` 与 `CUTCAT_REQUIRE_ORIGINAL_READER=qtav` 做原生 smoke，配合 `CUTCAT_REQUIRE_DML=1` 检查 DirectML 是否实际参与。遇到签名、许可或来源核验问题必须另行评估，构建成功不代表发布验收完成。
