# 音频素材库导入闭环

## 用户流程

素材库顶部提供“导入音频”和“从链接导入音频”。导入音频可以选择 WAV、MP3、AAC、FLAC、OGG、Opus、AIFF 等音频文件，也可以选择带音频流的视频。视频会在后台提取第一条音频流为 48 kHz、双声道 WAV，原视频不会被修改。

素材树中的“音频素材”是一个虚拟分类，兼容旧工程并始终存在。筛选只显示音频素材，拖动到音频轨即可使用。原始文件仍保持只读，导出的音频副本保存在应用的 `CutCat/audio-cache` 目录。

“从链接导入音频”只接受 HTTP 或 HTTPS 直链。应用会读取响应类型和 URL 文件名，自动补全扩展名，限制单文件 768 MiB，并在下载完成后用 FFprobe 解析时长、采样率和音频流。如果链接返回视频，随后自动提取音频。下载、解析和提取都可取消，失败不会向项目提交半成品。

## 开发边界

- 常规 Media Bin 的本地导入仍拒绝 URL 和网络共享路径，避免普通拖放产生隐式网络访问。
- 网络导入是用户点击后触发的独立工作流，使用固定 User-Agent、超时和大小上限。
- `lumen/audio_media_import.py` 负责下载、视频抽音频和探测。`lumen/ui_media_bins.py` 负责后台任务生命周期和原子导入。
- 生成的 `Media` 始终是 `has_video=False, has_audio=True`，因此不会把视频副本误放进音频轨。

## 回归入口

```powershell
G:\CutCat-native-test\.venv\Scripts\python.exe -m pytest tests/test_audio_media_import.py tests/test_media_bins_ui.py -q
```

