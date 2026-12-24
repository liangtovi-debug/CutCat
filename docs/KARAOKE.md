# 逐字高亮与字幕时钟

## 怎样使用

在字幕面板选择“逐字高亮”，设定文字颜色和高亮色，应用字幕样式。整条字幕从进入画面的第一帧开始完整显示。已经高亮的部分保持到字幕结束，第一帧就有高亮。只有一个词或只显示一帧时，整条字幕直接高亮。常规入场帧数不会影响高亮速度。

工程保存字幕起点和持续帧数。高亮按这段时长均分，**没有识别语音，也没有逐词时间戳**。需要准确对点时，请先按语句分割字幕，分别调整每条的起止帧。

在同一工程里切换字幕可以回到各自未提交的文字、时间、图层、语言、缓动和光标位置。“继续编辑新字幕”可返回尚未添加的内容。草稿只在当前编辑会话里保留。保存工程前请逐条点击“添加”或“更新”。原字幕被删除或内容已变时，不再把旧草稿套回去。应用样式可以单次撤销和重做。

## 时间与绘制规则

- 使用 Unicode 字形簇分段，宽字符逐簇，其他连续文字按空白与宽字符边界分词。组合音标、变体标记和零宽连接序列保留在原簇内。此规则没有做自然语言分词。多文字方向混排和复杂连写未经实机逐像素验收。
- 高亮步数取分段数、字幕帧数和 20 中的最小值。段数多时合并相邻段，最后一步覆盖全部内容。第 i 步从工程帧 `start + floor(i × duration / steps)` 开始，结束帧不显示。截取区间不会从头重算进度。需要换算输出采样率时，先减去区间起点，再取首个达到时刻的输出帧。
- 布局器先处理字形与换行，再把原文中的分段映射到各行。所有文字使用同一整块的位置和行基线。自动换行不增加步数，不搜索重复单词。实时贴图与 FFmpeg 共用时钟及位置。不同光栅化器与有损编码的边缘像素可能不同。描边、阴影和底框使用预设颜色。带底框的逐字高亮需要支持 [drawtext 显式框宽高](https://ffmpeg.org/doxygen/6.1/vf__drawtext_8c_source.html) 的 FFmpeg，Mac 测试使用 7.1.5。
- 预览播放器已接受有效的解码画面时，时间线与步进以该画面时间戳为准。Qt 的毫秒进度信号有时比实际画面快或慢一帧。过期回调、等待定位及当前预览失效的检查仍然有效。
- SDR 的 10 位 HEVC 和 16 位 PNG 不代表 HDR。HDR 路径需要另行验证 OpenColorIO，逐字高亮的底框和阴影组合会被明确拒绝。未提供自动歌词或语音对齐。

## 独立复核

使用本地配置好的 FFmpeg、ffprobe、带 RAQM 的 Pillow、PySide6 以及工程锁定的 Noto CJK 字体。无需账户或联网。

```sh
python -m pytest -q tests/test_caption_animation_gallery.py tests/test_caption_preview_clock.py tests/test_karaoke_clock.py tests/test_karaoke_delivery.py tests/test_karaoke_smoke.py tests/test_live_captions.py tests/test_caption_animations.py tests/test_capcut_ui_redesign.py
```

真实媒体用例独立计算字块和每帧应高亮的区域，检查静音合成片源的时间标记、实际解码颜色、帧数与位深。另有播放器录帧与操作记录。仅用测试短句与自制图像，未采集用户素材。

## 交互参考

[CapCut 的逐词节奏示例](https://www.capcut.com/resource/animate-three-words-in-a-video-tools-word-by-word-pacing)与[字幕高亮说明](https://www.capcut.com/features/how-to-make-karaoke-subtitles-capcut-workflow)用于区分视觉强调与需要准确时间信息的同步。[Premiere 的字幕样式说明](https://helpx.adobe.com/premiere/desktop/add-text-images/insert-captions/create-styles-for-captions.html)用于区分样式管理和各条字幕内容。剪辑猫当前采用工程级字幕样式，未增加新的工程字段。
