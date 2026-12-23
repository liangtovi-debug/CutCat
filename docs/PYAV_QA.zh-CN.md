# PyAV 原尺寸解码的本地 QA 构建

**仅供本机隔离验证。当前包含 PyAV 的构建不可发布、归档为正式安装包或上传给外部用户。** 此选项默认关闭，常规构建明确排除 `av` 模块。它不会联网下载组件，也不会改动主虚拟环境。

## 来源与许可

选用 [PyPI 上的 PyAV 19.1.0](https://pypi.org/project/av/19.1.0/#files)，文件名为 `av-19.1.0-cp312-abi3-win_amd64.whl`，SHA-256 为 `08f65c244f6101d295d0562d7fccec842322c6835559054408d5a07a47b85bd7`。本地锁定 Windows x64 和 CPython 3.12。每个入包文件单独验证大小和散列。

- PyAV 自身标注 BSD-3-Clause。构建保留该包的 `LICENSE.txt` 和 `AUTHORS.rst`。
- 该 wheel 随附 FFmpeg 9.1 的七个共享库。通过各自的 `*_license()` 读取到 LGPL v3 或更高版本，但实际 `*_configuration()` 同时包含 `--enable-libx264` 和 `--enable-libx265`。PE 导入表显示 `avcodec` 直接链接两者，不能靠不调用编码器或删掉 DLL 排除关联。
- [FFmpeg 的许可说明](https://www.ffmpeg.org/doxygen/trunk/md_LICENSE.html) 列出了与 libx264、libx265 组合时的 GPL 要求。仅保留 PyAV 的 BSD 声明无法覆盖这些原生组件。发行前需按 [FFmpeg 的合规指引](https://ffmpeg.org/legal.html) 复核全部库、对应源码、构建方式、再分发及编解码器授权。可另行验证不含这些编码库的解码专用构建，并重新锁定其来源和散列。

## 依赖布局

`av/_bundle.pyd` 内含注册子模块的原生入口，依赖 CPython 的 `python3.dll`、Windows 系统运行库及 `av.libs` 下的散列命名 DLL。原始包的 `av/__init__.py` 会注册该目录。保留 wheel 内部路径，避免与 Qt 的 FFmpeg 库重名或混用。闭包共含 27 个 DLL、一个原生扩展和九个 Python 初始化或版本文件。仅为本地审核保留相关声明和输入回执，构建的 `_internal/PYAV-QA-ONLY.txt` 标记不得删除。

## 可复现实验

提前在独立目录解出经过核对的官方 wheel。以下命令在项目根目录的专用构建会话中运行。不要将该目录加入构建解释器的 `PYTHONPATH`，也不要将 wheel 安装到应用主虚拟环境中。

```powershell
$env:CUTCAT_BUNDLE_PYAV = '1'
$env:CUTCAT_PYAV_SITE = (Resolve-Path 'build/uhd-qa/decoder/site').Path
& ../.venv/Scripts/python.exe -B scripts/build_app.py
& ../.venv/Scripts/python.exe -B scripts/pyav_bundle.py dist/LumenEdit-Draft/_internal
```

构建脚本只收集白名单内核验过的文件。构建完成后会复查全部文件、许可和回执，并拒绝重名 DLL 的重复副本。只设置目录不会启用该选项。恢复普通构建请清除当前进程的两个环境变量。

## 运行验收

1. 在不含开发源码和 PyAV 搜索路径的环境中启动本机冻结探针，确认导入版本为 19.1.0，`av._bundle.__file__` 位于包内 `av` 目录，实际加载的 27 个 DLL 均在同级 `av.libs` 下。静态文件清单不能代替这一步。
2. 分别用强制 D3D11VA 和软件解码读取同一短片，核对首帧、中途跳转和末帧的 Y、U、V。硬件必须同时满足解码上下文报告硬件已启用、实际得到 NV12 或 P010 平面、未发生回退。报告应区分实际解码次数和重复展示次数。
3. 验证原始帧尺寸和显示矩阵方向、全范围或有限范围、HLG 与普通 SDR 标记。29.97 素材在 59.94 时间线上复用同一个源帧，不表示新增了 59.94 次源解码。
4. 测试取消、缺失 DLL、代理启用时的原片读取、软件回退与正常退出。保留测量结果，避免保存用户画面。
