# 剪辑猫 Studio 的 Apple Silicon 本地测试版

适用于 arm64 Mac。使用 Python 3.12、本机 Xcode 命令行工具和干净的 Git 工作树。请把源码、临时目录、缓存和应用包放在支持符号链接和硬链接的 APFS 卷。素材可以从外接盘读取。遇到目标卷无法安全发布文件的提示时，先导出到 APFS，再复制到外接盘。

## 编译

在仓库根目录执行下列命令。首次准备字幕库会下载固定摘要的 GNU FriBidi 官方源码。编译使用 Meson、Ninja 和 Apple Clang。独立的外部 FFmpeg 和 ffprobe 必须可用，并且来自同一套安装。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test,build]'
MACOSX_DEPLOYMENT_TARGET=15.0 CFLAGS=-mmacosx-version-min=15.0 LDFLAGS=-mmacosx-version-min=15.0 \
  python scripts/provision_caption_runtime.py --build --report build/caption-runtime.json
# 如已单独安装用户目录的媒体工具，显式选择同一套安装
tools="$HOME/Library/Application Support/CutCat/Tools/ffmpeg-7/bin"
if [ -x "$tools/ffmpeg" ] && [ -x "$tools/ffprobe" ]; then
  export LUMEN_FFMPEG="$tools/ffmpeg" LUMEN_FFPROBE="$tools/ffprobe"
fi
python scripts/provision_ffmpeg.py --report build/ffmpeg-provenance.json
python scripts/provision_test_font.py --download --cache-dir build/cjk-fixture
export LUMEN_TEST_CJK_FONT_DIR="$PWD/build/cjk-fixture"
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_macos*.py tests/test_caption_runtime.py tests/test_wave[1-5]*.py
python scripts/build_app.py
python scripts/archive_native.py --extract-to build/archived-package
APP=build/archived-package/LumenEdit-Draft.app
codesign --verify --deep --strict "$APP"
QT_QPA_PLATFORM=offscreen python scripts/run_native_smoke.py \
  --executable "$APP/Contents/MacOS/LumenEdit-Draft" \
  --archive dist/LumenEdit-Draft-macOS.tar.gz --timeout 600
```

再次验证时，请给解压目录、烟测的 `--output` 和 `--diagnostics` 分别指定新路径，保留之前的收据。打包脚本保持内部可执行文件名 LumenEdit-Draft，便于原有归档与验证脚本定位。可把完成验证的 .app 复制并改名后使用。

## 工具和字体

首次设置、旧版路径重新确认和故障排查，请参阅 [Mac 媒体工具设置指南](MAC_MEDIA_TOOLS.zh-CN.md)。

* Finder 通常不继承终端的 PATH。可以在帮助菜单的 FFmpeg 设置里选择两个可执行文件。显式环境变量和保存的选择优先。找不到 PATH 工具时，应用检查当前用户拥有的 `~/Library/Application Support/CutCat/Tools/ffmpeg-7/bin` 和 Homebrew 路径。请勿混用两套工具。外部工具独立于应用，换电脑时需另外准备。
* 开发测试使用完整的 FFmpeg 7。字幕、缩放、变速、防抖和额外导出格式需要相应滤镜及编码器。仅基础检查通过不能证明支持全部格式。使用 `--lumen-runtime-check` 可检查基础清单，仍需实际导出验证。
* 应用内的 FriBidi 由绝对路径加载，安装名匹配 Pillow 的动态加载要求。原始源码、许可证、构建方法和校验信息保存在 `Contents/Resources/CutCatFriBidi`。开发环境可以用 `LUMEN_FRIBIDI_DIR` 指定已验证的目录。打包应用忽略此变量。
* 新项目优先选择同时满足预览和导出要求的本地中文字体。已保存项目沿用原设置。缺少所选字体时，请选择具有对应字形且允许使用的本机字体。Noto 测试字体仅用于验证。
* Apple Silicon 的 AV1 自定义码率保护仍生效。可选择自动质量，或使用 H.265 的目标码率。麦克风仅供用户主动录制旁白或语音指令时使用。

该构建使用本机临时签名。没有 Developer ID 发布签名或 Apple 公证。完整回归、真机音频设备和发行许可审查另行验证。
